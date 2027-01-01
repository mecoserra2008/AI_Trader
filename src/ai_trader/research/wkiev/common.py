"""WKIEV shared pieces (IDEATION-22 2027-01-02a programme WKIEV, charter v4; frozen at the premise commit).

Ids: D-WKIEV-P (premise, descriptive), MEC-IEV-WKTREND (primary, mechanical 0.26: is the Saturday D+1 implied-variance
discount growing era by era?), MEC-IEV-WKND (mechanical 0.26: is the Saturday discounted?), MEC-IEV-HOLWK (mechanical 0.26:
is a NYSE holiday priced like a Saturday?) and, when the premise's holdout power is below 0.5, IP-1 later reads (-L).

Inputs (read-only): OPTREL's day rows data/research/optrel/days_BTC.parquet (w1 = D+1-expiry ATM total implied variance at D
08:00 UTC from O6F's estimator on the OPTW2 / SVIX fits), ETHOPT's data/research/ethopt/days_ETH.parquet (ETH arm), HOLOPT's
frozen holiday list, release calendar, holiday matched rule and bn1h realised variance over 08:00 -> 08:00 (holopt.common,
holopt.stats; read-only imports). THE OPTION FILES (data/research/options*, opx, deribit_ticks) ARE NOT OPENED: every number
here comes from the built day rows. Outputs go to data/research/wkiev/ (guarded, < 20 MB). Nothing is downloaded, deleted,
started or stopped.

Saturday matched rule (the ideation's text, fixed here): for a Saturday d the Tuesday, Wednesday and Thursday of d's week
(d-4, d-3, d-2) and of the adjacent weeks (d-11 .. d-9 and d+3 .. d+5) that are not NYSE holidays, have no CPI / NFP / FOMC
date within 3 calendar days, hold an ok row and lie on the same side of the IS / HO cut as d; >= 2 needed.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "wkiev"
CAP = OUT / "append"
ROWS_BTC = ROOT / "data" / "research" / "optrel" / "days_BTC.parquet"
ROWS_ETH = ROOT / "data" / "research" / "ethopt" / "days_ETH.parquet"
OPTREL_RES = ROOT / "data" / "research" / "optrel" / "res.json"
HOLOPT_RES = ROOT / "data" / "research" / "holopt" / "res.json"
VERSION = "wkiev.v1"
PROGRAMME = "WKIEV"
SEED = 20270102
CUT = date(2026, 7, 1)                        # research.knowledge_cutoff
LAST = date(2026, 12, 17)                     # O6F's LAST (the D+1 expiry settles inside the perp file)
T0 = date(2020, 1, 1)                         # t = years since 2020-01-01

SEGS = {"P2020": (date(2020, 1, 1), date(2021, 1, 1)), "E1": (date(2021, 1, 1), date(2023, 1, 1)),
        "E2": (date(2023, 1, 1), date(2024, 7, 1)), "E3": (date(2024, 7, 1), CUT), "HO": (CUT, LAST + timedelta(days=1))}
IS_SEGS = ("P2020", "E1", "E2", "E3")
MATCH_OFFSETS = (-11, -10, -9, -4, -3, -2, 3, 4, 5)   # Tue / Wed / Thu of the previous, same and next week of a Saturday
EXCL_DAYS = 3                                 # no CPI / NFP / FOMC date within 3 calendar days of a matched day
MIN_MATCHED = 2
MIN_CELL = 3
BLOCK_LEVEL = 4                               # week blocks of the level bootstrap (consecutive Saturdays share matched days up to lag 2)
BLOCK_TREND = 13                              # 13-week blocks: era-label permutation (trend null) and the planted-zero worlds
N_BOOT = 4_000
N_PERM = 4_000
N_WORLD = 1_000                               # size / power worlds
N_BOOT_WORLD = 500                            # bootstrap / permutation reps inside one world
SIZE_TOL = 0.06                               # a real-design size above this -> the wider lines (decided before registration)

IDS = ("D-WKIEV-P", "MEC-IEV-WKTREND", "MEC-IEV-WKND", "MEC-IEV-HOLWK")
PRIOR = {"MEC-IEV-WKTREND": 0.26, "MEC-IEV-WKND": 0.26, "MEC-IEV-HOLWK": 0.26}
FAMILY = "O6FOMC"                             # OPTREL's / HOLOPT's registry label; ledger.family_of -> OPTIONS (checked in the premise)
LATER_READ = "2028-01-10"
LATER = (date(2027, 1, 1), date(2028, 1, 1))


def seg_of(d: date) -> str | None:
    for s, (a, b) in SEGS.items():
        if a <= d < b:
            return s
    return None


def side(d: date) -> str:
    return "IS" if d < CUT else "HO"


def years(d: date) -> float:
    return (d - T0).days / 365.25


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/wkiev/" not in s + "/" or "/data/research/options" in s or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/wkiev/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("WKIEV: premise.json missing (run D-WKIEV-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"WKIEV: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ calendar, rows (HOLOPT's frozen pieces)
def holidays() -> list[date]:
    from ai_trader.research.holopt import common as HC

    return HC.holidays()


def calendar() -> dict:
    from ai_trader.research.holopt import common as HC

    return HC.calendar()


def rows(path: Path = ROWS_BTC, key: str = "w1", last: date = LAST) -> dict:
    from ai_trader.research.holopt import common as HC

    return HC.rows(path, key, last)


def row_table(path: Path = ROWS_BTC) -> dict:
    from ai_trader.research.holopt import common as HC

    return HC.row_table(path)


def rv08(sym: str = "BTCUSDT") -> dict:
    from ai_trader.research.holopt import common as HC

    return HC.rv08(sym)


def src_label(d: date) -> str:
    from ai_trader.research.holopt import common as HC

    return HC.src_label(d)


def rel_days(cal: dict) -> set:
    return set(cal["fomc"]) | set(cal["cpi"]) | set(cal["nfp"])


def near_rel(cal: dict) -> set:
    """Every date within EXCL_DAYS calendar days of a CPI / NFP / FOMC date."""
    return {x + timedelta(days=k) for x in rel_days(cal) for k in range(-EXCL_DAYS, EXCL_DAYS + 1)}


def sat_matched(d: date, hol: set, near: set, val: dict | None = None, exclude: date | None = None, last: date = LAST,
                split: bool = True) -> list[date]:
    """The Saturday rule's matched weekdays for anchor Saturday d (see module doc); `exclude` drops one day (relabel worlds);
    `last` / `split` let the later reads use 2027 rows (no IS / HO cut inside 2027)."""
    out = []
    for k in MATCH_OFFSETS:
        m = d + timedelta(days=k)
        if m == exclude or m in hol or m in near or (split and side(m) != side(d)) or m > last:
            continue
        if val is not None and m not in val:
            continue
        out.append(m)
    return out


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env WKIEV_SCRATCH, else the system temp dir), never the repo."""
    import subprocess
    import tempfile

    root = Path(os.environ.get("WKIEV_SCRATCH") or tempfile.gettempdir()) / "wkiev_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml", "scripts/ops/desk_start.sh"):
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=ROOT, capture_output=True)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("WKIEV",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob
    (a new day file's '# Diary' header is captured separately so the commit can drop it when origin has the file)."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as DY

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = DY.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.startswith(b"# Diary"):
        b_md = b_md[b_md.index(b"\n## ") + 1:] if b"\n## " in b_md else b_md
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
