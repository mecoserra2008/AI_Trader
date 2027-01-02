"""TFFDIV shared pieces (IDEATION-23 2027-01-02b programme TFFDIV, charter v4; frozen at the premise commit).

Ids: D-TFFDIV-P (premise, descriptive), D-COTR-STEP (a replay of OSA-COTR-BTC's recorded IS statistic with the two CME Bitcoin
TFF steps neutralised; descriptive, no new verdict), DIR-TFF-AMLF-NQ (direction, 0.03: follow asset managers against leveraged
funds in Nasdaq futures) and, when the premise's holdout power is < 0.5, its IP-1 later read DIR-TFF-AMLF-NQ-L.

Inputs (read-only): data/raw/cftc/gpe5-46if.parquet (CFTC TFF futures-only; Nasdaq mini 209742, E-mini S&P 500 13874A, CME
Bitcoin 133741) through TFFNQ's frozen reader (tffnq.data.tff_weekly: largest-OI row per report date, cotx_data.weekly_keep,
release_date, shutdown reports out: FEEDQA's point-in-time rule); data/research/cotx/raw NQ_F / ES_F daily closes through
BTCNQ2's frozen btcnq2.data.closes / expiry_rows (the yfinance continuous-contract roll QA: the expiry-row and next-row returns
are removed). Outputs go to data/research/tffdiv/ (guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped.
SPY / SPYUSDT are excluded (never read).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tffdiv"
CAP = OUT / "append"
TFF_FILE = ROOT / "data" / "raw" / "cftc" / "gpe5-46if.parquet"
VERSION = "tffdiv.v1"
PROGRAMME = "TFFDIV"
SEED = 20270105
CUT = "2026-07-01"                             # research.knowledge_cutoff
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
FETCH_DATE = date(2026, 12, 22)                # data/raw/cftc fetch: every used report must be released by then
LAST_DAY = "2026-12-22"                        # cotx rows of 2026-12-22 were fetched intraday (BTCNQ2): daily rows < this

CODE_NQ = "209742"                             # NASDAQ-100 STOCK INDEX (MINI) to 2022-02-01, NASDAQ MINI from 2022-02-08 (one code)
CODE_ES = "13874A"                             # E-MINI S&P 500 STOCK INDEX to 2022-02-01, E-MINI S&P 500 from 2022-02-08 (arm)
CODE_BTC = "133741"                            # CME Bitcoin (RB-1 and D-COTR-STEP only)
NQF, ESF = "NQ_F", "ES_F"

# ---------------------------------------------------------------------------------------------------- DIR-TFF-AMLF-NQ
# periods by ENTRY date [lo, hi); IS trades must also exit before CUT (purged)
PERIODS = {"P1": ("2010-01-01", "2019-01-01"), "P2": ("2019-01-01", "2023-01-01"), "P3": ("2023-01-01", CUT)}
PERIOD_NAMES = {"P1": "2010-2018", "P2": "2019-2022", "P3": "2023-26H1"}
Z_WIN, Z_MIN = 156, 52                         # z156 of each net long share over usable reports (>= 52), H-COTR / cotx convention
DEC_WIN, DEC_MIN = 156, 52                     # trailing window of s for the decile thresholds (includes the current report)
DEC_Q = 0.10                                   # top / bottom decile
H_WEEKS = 4                                    # hold (primary); arms 2 and 8
H_ROWS = {2: 10, 4: 20, 8: 40}                 # trading rows per hold
EWMA_LAM, EWMA_MIN = 0.97, 60                  # ex-ante daily sigma through the entry close (cotx convention)
TICK_USD, COMM_USD, MULT = {NQF: 5.0, ESF: 12.5}, 2.50, {NQF: 20.0, ESF: 50.0}   # 1 tick + USD 2.50 per side (COTX costs)
ROLL_EVERY = 63                                # expected rolls per hold = rows / 63, each 2 ticks + 2 commissions
N_WORLDS = 400                                 # per null family
SHIFT_MIN = 52                                 # circular-shift worlds: offsets that are multiples of 13 reports in [52, n - 52]
MIN_N = {"pooled": 100, "period": 20, "HO": 5, "L": 15}   # active trades required per cell
SIZE_TOL = 0.06                                # sizes after the lines must be <= this
MUS = (0.10, 0.20, 0.30)                       # planted mean rule return, sd units per trade (power)
STEP_DA = 0.20                                 # TFFNQ's one-report step threshold on a share ...
STEP_PERSIST = 0.15                            # ... kept as a reporting step only if the 8-report mean after vs the 26 before differ by
STEP_LATE = 0.10                               # > 0.15 (same sign) and reports k+18 .. k+25 still differ by > 0.10 (no reversal)
STEP_PRE = 26                                  # base window: the 26 reports before the jump (not 8: a spike's end is no step)

# ---------------------------------------------------------------------------------------------------- later read
LATER = ("2027-01-01", "2029-01-01")           # entries in calendar 2027-2028
LATER_READ = "2029-02-15"
N_LATER = 100                                  # expected 2027-28 reports (weekly, minus holiday / shutdown slack)

# ---------------------------------------------------------------------------------------------------- D-COTR-STEP
BTC_STEPS = (date(2021, 11, 2), date(2024, 9, 17))   # TFFNQ's two CME Bitcoin steps (RB-1 reproduces them)
STEP_DROP_DAYS = 91                                  # 'step quarters': reports in [step, step + 91 days) dropped

IDS = ("D-TFFDIV-P", "D-COTR-STEP", "DIR-TFF-AMLF-NQ", "DIR-TFF-AMLF-NQ-L")
PRIOR = {"DIR-TFF-AMLF-NQ": 0.03, "DIR-TFF-AMLF-NQ-L": 0.03}
FAMILY = "COTX-TFF"                            # COT direction rules (H-COTX-*): ledger.family_of -> EXTERNAL (checked in the premise)
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def period_of(entry: str, exit_: str | None = None) -> str | None:
    """Period of a trade by its entry date; IS trades must exit before CUT, HO trades enter on or after CUT."""
    if entry >= CUT:
        return "HO" if (exit_ is None or exit_ < LAST_DAY) else None
    if exit_ is not None and exit_ >= CUT:
        return None
    for s, (a, b) in PERIODS.items():
        if a <= entry < b:
            return s
    return None


def nw_lag(h_weeks: int) -> int:
    return int(h_weeks)


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tffdiv/" not in s + "/" or "/data/lake" in s or "/data/raw" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tffdiv/)")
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


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def sha_src(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


PINNED = ("common.py", "data.py", "stats.py", "run.py", "later.py")
INPUTS = ("data/raw/cftc/gpe5-46if.parquet", "data/research/cotx/raw/NQ_F.parquet", "data/research/cotx/raw/ES_F.parquet",
          "data/research/cotx/raw/BTC_F.parquet")
PARENT_PINS = {   # frozen parent code imported read-only (pins as stored in the parents' premise.json)
    "tffnq": {"common.py": "f1740041f267c2d3", "data.py": "8d1867832337db47", "stats.py": "d540ef76b3470d75",
              "run.py": "22d44eb2828827e5", "later.py": "d1b3405acc7987af"},
    "tffbtc": {"common.py": "8c9254242ac08048", "data.py": "cda1587b254a2c22", "stats.py": "169bd205babfe240",
               "run.py": "87153f292cdb8b84", "later.py": "2b49ea58a2e6c267"},
    "btcnq2": {"common.py": "872f6aa7edad456b", "data.py": "9b5433e152d6689c", "stats.py": "66f3fdb5900e5e1b",
               "run.py": "7eefc44c0316d6a4", "later.py": "ce834f964a637144"},
}


def pins() -> dict:
    here = Path(__file__).resolve().parent
    return {f: sha_src(here / f) for f in PINNED}


def parent_pins_now() -> dict:
    base = Path(__file__).resolve().parent.parent
    return {m: {f: sha_src(base / m / f) for f in fs} for m, fs in PARENT_PINS.items()}


def input_hashes() -> dict:
    return {rel: sha_file(ROOT / rel) for rel in INPUTS}


def gate(check_inputs: bool = True) -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed, the code pins and input hashes unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFFDIV: premise.json missing (run D-TFFDIV-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFFDIV: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    now_p = pins()
    bad = [k for k, v in (pr.get("pins") or {}).items() if now_p.get(k) != v]
    if bad:
        raise SystemExit(f"TFFDIV: pinned code changed since the premise (RB-1): {bad}")
    if parent_pins_now() != PARENT_PINS:
        raise SystemExit("TFFDIV: frozen parent code (tffnq / tffbtc / btcnq2) changed (RB-1)")
    if check_inputs:
        now_h = input_hashes()
        badh = [k for k, v in (pr.get("inputs") or {}).items() if now_h.get(k) != v]
        if badh:
            raise SystemExit(f"TFFDIV: inputs changed since the premise (RB-1): {badh}")
    return pr


def today() -> date:
    return datetime.now(UTC).date()


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env TFFDIV_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("TFFDIV_SCRATCH") or tempfile.gettempdir()) / "tffdiv_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml", "scripts/ops/desk_start.sh"):
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=ROOT, capture_output=True, check=False)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFFDIV",)) -> dict:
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
