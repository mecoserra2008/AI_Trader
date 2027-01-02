"""VIXTIE shared pieces (IDEATION-23 2027-01-02b programme 1, charter v4; frozen at the premise commit).

Ids: D-VIXTIE-P (premise, descriptive), MEC-VIXTIE-ALT (primary, mechanical 0.26: ETH's and an alt basket's daily z-beta to
NQ_F is higher when VIX sits in its trailing top tercile than in its bottom tercile, 2021-22 and 2024H2-26H1), OSA-VIXTIE-TRIG
(own structural 0.20: the VIX tercile state forecasts BTC_F's next-20-row beta to NQ_F better than NQ's trailing realised
variance), MEC-VIXTIE-BTC1H (mechanical 0.26: BTC's hourly z-beta to NQ_F 1h is higher in top-tercile VIX states, cash and
Globex hours) and, when the premise's holdout power is < 0.5, the IP-1 later reads (-L).

Inputs (read-only): data/research/cotx/raw NQ_F / ES_F / BTC_F daily closes (btceq.data.cotx_close, frozen),
data/raw/ext/IDX_VIX_1d, IDX_VIX3M_1d, IDX_VIX9D_1d, IDX_VVIX_1d closes, casclong/bn1h ETH / SOL / XRP / DOGE / ADA / BNB / BTC
USDT bars (vovrep.data.bn_bars, frozen), data/raw/ext/NQ_F_1h with TFSESSX's QA (btceq.data.panel, frozen). Outputs go to
data/research/vixtie/ (guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped; SPY / SPYUSDT is excluded.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "vixtie"
CAP = OUT / "append"
VERSION = "vixtie.v1"
PROGRAMME = "VIXTIE"
SEED = 20270104
DAY = 86_400_000
H1 = 3_600_000
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
CUT = "2026-07-01"                             # research.knowledge_cutoff
NQF, ESF, BTCF = "NQ_F", "ES_F", "BTC_F"

# ---------------------------------------------------------------------------------------------------- MEC-VIXTIE-ALT
ETH = "ETHUSDT"
ALTS = ("SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "BNBUSDT")   # equal-weight basket (mean of the five log returns)
BTC = "BTCUSDT"                                # venue arm only (BTCNQ2's VIX arm on BTC_F was seen)
CLOCK_OPEN_ET = 15                             # crypto close = close of the bn1h bar opening 15:00 ET (ends 16:00 ET)
ERAS = {"E1": ("2021-01-01", "2023-01-01"), "E2": ("2023-01-01", "2024-07-01"), "E3": ("2024-07-01", CUT)}
VERDICT_ERAS = ("E1", "E3")                    # E2 is an arm (20 top-tercile days on the 252-day rule)
HO = (CUT, "2026-12-22")                       # the 2026-12-22 cotx rows were fetched intraday: out
VIX_WIN, VIX_WIN_ARM = 252, 756                # trailing VIX closes for the terciles (756-day arm)
N_WORLDS = 400
B0_GRID = (0.0, 0.15, 0.30, 0.45)              # common z-beta planted in the null worlds (cancels except in 'raw')
ERA_B0 = ((0.15, 0.45), (0.45, 0.15))          # era-varying constant betas (E1, E3): the Simpson check of a naive pooled fit
DELTAS = (0.05, 0.10, 0.15)                    # planted top - bottom differences (power)
POWER_B0 = 0.30
SIZE_TOL = 0.06
MIN_STATE = {"era": 30, "HO": 20, "L": 20}     # fewer days in either state -> inconclusive (data)
SHIFT_MIN_W = 8

# ---------------------------------------------------------------------------------------------------- MEC-VIXTIE-BTC1H
SEGS1H = {"IS": ("2024-08-01", CUT), "HO": (CUT, "2026-12-23")}
SESSIONS = ("cash", "glob")
N_WORLDS_1H = 200
SHIFT_MIN_D_1H = 14                            # whole-week shifts of at least two weeks
DELTAS_1H = (0.05, 0.10, 0.15)
MIN_STATE_1H = {"IS": 300, "HO": 100, "L": 100}   # hours per state and session

# ---------------------------------------------------------------------------------------------------- OSA-VIXTIE-TRIG
TRIG_FROM = "2020-01-01"                       # first monthly origin
TRIG_H = 20                                    # forward rows of the realised beta
TRIG_HMIN = 15                                 # finite pairs required in the forward window
RV_N, RV_MIN = 20, 15                          # NQ trailing realised variance (raw log returns after the roll QA)
TRAIN_MIN = 250                                # sub-origins before the first fit
NW_LAG = 3
TRIG_SHIFT_MIN = 252                           # no-signal features: circular shifts of at least a year of rows
N_WORLDS_TRIG = 300
N_INNER = 100                                  # inner worlds for the ideation-line check (planted worlds only)
N_PLANT = 150

# ---------------------------------------------------------------------------------------------------- later reads
LATER_ALT = ("2027-01-01", "2028-01-01")
LATER_ALT_READ = "2028-01-10"
LATER_1H = ("2027-01-04", "2027-07-01")
LATER_1H_READ = "2027-07-12"
LATER_TRIG = ("2027-01-01", "2027-12-01")      # monthly origins whose forward window ends in 2027
LATER_TRIG_READ = "2028-01-10"

IDS = ("D-VIXTIE-P", "MEC-VIXTIE-ALT", "OSA-VIXTIE-TRIG", "MEC-VIXTIE-BTC1H")
PRIOR = {"MEC-VIXTIE-ALT": 0.26, "OSA-VIXTIE-TRIG": 0.20, "MEC-VIXTIE-BTC1H": 0.26,
         "MEC-VIXTIE-ALT-L": 0.26, "OSA-VIXTIE-TRIG-L": 0.20, "MEC-VIXTIE-BTC1H-L": 0.26}
FAMILY = "DESKAUD"                             # BTCNQ2's registry label; ledger.family_of -> FORECAST (checked in the premise)


def era_of(ds: str) -> str | None:
    for p, (a, b) in ERAS.items():
        if a <= ds < b:
            return p
    return None


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/vixtie/" not in s + "/" or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/vixtie/)")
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
        raise SystemExit("VIXTIE: premise.json missing (run D-VIXTIE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"VIXTIE: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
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
    """Origin copies of the ledger inputs in scratch (env VIXTIE_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("VIXTIE_SCRATCH") or tempfile.gettempdir()) / "vixtie_ledger_root"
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("VIXTIE",)) -> dict:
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
