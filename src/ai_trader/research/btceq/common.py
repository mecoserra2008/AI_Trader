"""BTCEQ shared pieces (IDEATION-21 2027-01-01a programme 6, charter v4; frozen at the premise commit).

Ids: D-BTCEQ-P (premise, descriptive), MEC-BTCEQ-USHRS (primary, mechanical 0.26: BTC's beta to NQ_F in US cash hours vs
Globex-only hours of the same trade days), MEC-BTCEQ-CORR-L (post hoc 0.03 later read: CME BTC vs ES daily correlation in
2027 against the 2019-2022 mean of yearly correlations) and, if the premise's holdout power is < 0.5, MEC-BTCEQ-USHRS-L.

Inputs (read-only): data/raw/ext/{NQ_F,ES_F}_1h.parquet (yfinance continuous front month, bars on the UTC hour grid, 2024-08-01
.. 2026-12-22) with DISCX's frozen restatement of TFSESSX's D-EXT1H-QA (17:00 ET and off-grid bars out; quarterly roll weeks,
defect dates and NYSE early closes removed: discx.data.fut_raw / fut_flags), casclong/bn1h BTCUSDT / ETHUSDT through
vovrep.data.bn_bars (main file + refresh, filler runs screened), cotx/raw BTC_F / ES_F / BTC-USD daily (the later read and
CRYEQ's stress days). Outputs go to data/research/btceq/ (guarded, < 20 MB). Nothing is downloaded, deleted, started or
stopped; SPY / SPYUSDT is excluded (never read).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "btceq"
CAP = OUT / "append"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
VERSION = "btceq.v1"
PROGRAMME = "BTCEQ"
SEED = 20270102
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
CUT = "2026-07-01"                             # research.knowledge_cutoff

# ---------------------------------------------------------------------------------------------------- MEC-BTCEQ-USHRS
FUT, FUT_ARM = "NQ_F", "ES_F"
BTC, ETH = "BTCUSDT", "ETHUSDT"
SEGS = {"IS": ("2024-08-01", CUT), "HO": (CUT, "2026-12-23")}   # by Globex trade date [lo, hi)
CASH_HOURS = (10, 11, 12, 13, 14, 15)          # ET hour of the bar open: bars wholly inside 09:30-16:00 ET
GLOB_HOURS = (18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8)   # bars wholly inside 18:00-09:30 ET (same trade date)
OPEN_BAR, POST_BAR = 9, 16                     # the 09:00 bar straddles the 09:30 open; 16:00-17:00 is post-close Globex
SIG_DAYS = 30                                  # trailing calendar days of 1h returns for the vol standardisation
SIG_MIN = {"fut": 200, "crypto": 500}          # minimum returns in the trailing window
MIN_PER_SESSION = 3                            # a trade day needs >= 3 cash and >= 3 Globex pairs
MIN_DAYS = 60                                  # fewer usable days in a segment -> inconclusive
N_BOOT = 5000                                  # day-cluster bootstrap (run)
N_BOOT_SIM = 2000                              # inside the PS-1(d) worlds (one counts matrix per segment)
SHIFT_MIN_D = 14                               # null worlds: BTC shifted by d whole days, d in [14, span - 14]
B0_GRID = (0.0, 0.15, 0.30)                    # common beta planted in the null worlds (no real beta is computed)
DELTAS = (0.05, 0.10, 0.15)                    # planted cash - Globex differences (power)
POWER_B0 = 0.15
SIZE_TOL = 0.06                                # a bare-rule size above this -> the design lines decide (fixed before the check)

# ---------------------------------------------------------------------------------------------------- MEC-BTCEQ-CORR-L
CORR_REF_YEARS = (2019, 2020, 2021, 2022)
CORR_SD_N = 60                                 # trailing rows for the daily vol standardisation
CORR_MIN_N = 150                               # fewer 2027 pairs -> data-failed
CORR_BLOCK = 5.0                               # stationary bootstrap mean block (days) for the Fisher-z calibration
CORR_NBOOT = 2000
LATER_CORR = ("2027-01-01", "2028-01-01")
LATER_CORR_READ = "2028-01-10"
LATER_USHRS = ("2027-01-04", "2027-07-01")     # if registered (IP-1)
LATER_USHRS_READ = "2027-07-12"

IDS = ("D-BTCEQ-P", "MEC-BTCEQ-USHRS", "MEC-BTCEQ-CORR-L", "MEC-BTCEQ-USHRS-L")
PRIOR = {"MEC-BTCEQ-USHRS": 0.26, "MEC-BTCEQ-CORR-L": 0.03, "MEC-BTCEQ-USHRS-L": 0.26}
FAMILY = "DESKAUD"                             # CRYEQ's registry label; ledger.family_of -> FORECAST (checked in the premise)


def seg_of(ds: str) -> str | None:
    for s, (a, b) in SEGS.items():
        if a <= ds < b:
            return s
    return None


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/btceq/" not in s + "/" or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/btceq/)")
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
        raise SystemExit("BTCEQ: premise.json missing (run D-BTCEQ-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"BTCEQ: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def today() -> date:
    return datetime.now(UTC).date()


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env BTCEQ_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("BTCEQ_SCRATCH") or tempfile.gettempdir()) / "btceq_ledger_root"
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("BTCEQ",)) -> dict:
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


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))
