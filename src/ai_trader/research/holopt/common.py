"""HOLOPT shared pieces (IDEATION-21 2027-01-01a programme 1, charter v4; frozen at the premise commit).

Ids: D-HOLOPT-P (premise, descriptive), MEC-IEV-USHOL (primary, mechanical 0.26), MEC-HOLVRP-BTC (mechanical 0.26) and the
later read MEC-IEV-USHOL-L (the 2027 holidays, read on or after 2028-01-10).

Inputs (read-only): OPTREL's day rows data/research/optrel/days_BTC.parquet (w1 = D+1-expiry ATM total implied variance at D
08:00 UTC from O6F's estimator on the OPTW2 / SVIX fits; built by OPTREL), ETHOPT's data/research/ethopt/days_ETH.parquet (ETH
arm), USHOL's frozen holiday list (ushol.data.gap_holidays: weekdays without a QQQ row), release calendar (ushol.data.calendar)
and matched rule (ushol.data.matched with USHOL's registered rule 'frozen'), DESKXR's bn1h frame for the realised side.
THE OPTION FILES (data/research/options*, opx, deribit_ticks) ARE NOT OPENED by this programme; the premise's RB-1 re-pricing
reads only the OPTW2 / SVIX fits derived from them (optw3.common.Ctx3, as OPTREL's build and ETHOPT's premise did).
Outputs go to data/research/holopt/ (guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "holopt"
CAP = OUT / "append"
ROWS_BTC = ROOT / "data" / "research" / "optrel" / "days_BTC.parquet"
ROWS_ETH = ROOT / "data" / "research" / "ethopt" / "days_ETH.parquet"
OPTREL_RES = ROOT / "data" / "research" / "optrel" / "res.json"
USHOL_RES = ROOT / "data" / "research" / "ushol" / "res.json"
VERSION = "holopt.v1"
PROGRAMME = "HOLOPT"
SEED = 20270101
CUT = date(2026, 7, 1)                        # research.knowledge_cutoff
LAST = date(2026, 12, 17)                     # O6F's LAST (the D+1 expiry must settle inside the perp file)
ARTEFACT = date(2026, 12, 22)                 # QQQ's last row is 2026-12-21: 12-22 is not a holiday (never counted)

SEGS = {"P2020": (date(2020, 1, 1), date(2021, 1, 1)), "E1": (date(2021, 1, 1), date(2023, 1, 1)),
        "E2": (date(2023, 1, 1), date(2024, 7, 1)), "E3": (date(2024, 7, 1), CUT), "HO": (CUT, LAST + timedelta(days=1))}
IS_SEGS = ("P2020", "E1", "E2", "E3")
IS_SEGS_ID = {"MEC-IEV-USHOL": IS_SEGS, "MEC-HOLVRP-BTC": ("E1", "E2", "E3")}   # bn1h (the realised side) starts 2021-01-01
RULE = "frozen"                               # USHOL's registered matched rule (data/research/ushol/premise.json)
MIN_MATCHED = 2
MIN_CELL = 3                                  # >= 3 holidays per cell
MIN_POOL = 4                                  # null pool per (segment, weekday, month); fewer -> months m-1 .. m+1
CLUSTER_DAYS = 10                             # holidays within 10 calendar days share a placebo shift (Christmas / New Year)
SHIFTS = tuple(k for k in range(-6, 7) if abs(k) >= 2)   # placebo shift in weeks (same weekday, about the same season)
N_NULL = 20_000
N_PLACEBO = 4_000
SIZE_TOL = 0.06                               # placebo size above this -> the wider thresholds (decided before registration)

IDS = ("D-HOLOPT-P", "MEC-IEV-USHOL", "MEC-HOLVRP-BTC", "MEC-IEV-USHOL-L")
PRIOR = {"MEC-IEV-USHOL": 0.26, "MEC-HOLVRP-BTC": 0.26, "MEC-IEV-USHOL-L": 0.26}
FAMILY = "O6FOMC"                             # OPTREL's registry label; ledger.family_of -> OPTIONS (checked in the premise)
LATER_READ = "2028-01-10"
LATER = (date(2027, 1, 1), date(2028, 1, 1))


def seg_of(d: date) -> str | None:
    for s, (a, b) in SEGS.items():
        if a <= d < b:
            return s
    return None


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/holopt/" not in s + "/" or "/data/research/options" in s or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/holopt/)")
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
        raise SystemExit("HOLOPT: premise.json missing (run D-HOLOPT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"HOLOPT: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ holidays, calendar, rows
def holidays(start: date = date(2015, 1, 1)) -> list[date]:
    """USHOL's frozen gap list (weekdays without a QQQ row up to QQQ's last row 2026-12-21); 12-22 never enters."""
    from ai_trader.research.ushol import data as UD

    return [d for d in UD.gap_holidays(start) if d != ARTEFACT]


def calendar() -> dict:
    from ai_trader.research.ushol import data as UD

    return UD.calendar()


def matched(D: date, hol: set, cal: dict, rule: str = RULE) -> list[date]:
    from ai_trader.research.ushol import data as UD

    return UD.matched(D, hol, cal, rule)


def rows(path: Path = ROWS_BTC, key: str = "w1", last: date = LAST) -> dict:
    """{date: value} of ok rows with finite positive `key` up to O6F's LAST."""
    import polars as pl

    d = pl.read_parquet(path).filter(pl.col("ok").fill_null(False))
    out = {}
    for r in d.iter_rows(named=True):
        v = r.get(key)
        if r["day"] <= last and finite(v) and v > 0:
            out[r["day"]] = float(v)
    return out


def row_table(path: Path = ROWS_BTC) -> dict:
    import polars as pl

    return {r["day"]: r for r in pl.read_parquet(path).iter_rows(named=True)}


def src_label(d: date) -> str:
    """DCHK20's D-OPTFIT-SRC convention for BTC fits: OPTW2 on the trade history to 2026-11-13, then OPX every-print fits to
    2026-12-04, then the SVIX tick-built extension."""
    return "optw2<-history" if d <= date(2026, 11, 13) else ("opx_every_print" if d <= date(2026, 12, 4) else "svix_ext")


def rv08(sym: str = "BTCUSDT") -> dict:
    """{date: bn1h realised variance over D 08:00 -> D+1 08:00 UTC} (DESKXR's frozen bn1h frame, SIGNAT's next24 at 08:00
    closes; the option window of w1)."""
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.signat import data as GD

    f, _ = DXD.bn_bars_frame(sym)
    ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    rv, _ = GD.next24(ts, f["ret"].to_numpy().astype(float))
    out = {}
    for t, v in zip(ts, rv, strict=True):
        if t % 86_400_000 == 8 * 3_600_000 and np.isfinite(v) and v > 0:
            out[datetime.fromtimestamp(int(t) / 1000, UTC).date()] = float(v)
    return out


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env HOLOPT_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("HOLOPT_SCRATCH") or tempfile.gettempdir()) / "holopt_ledger_root"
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("HOLOPT",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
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
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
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
