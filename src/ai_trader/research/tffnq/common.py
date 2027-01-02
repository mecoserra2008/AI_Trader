"""TFFNQ shared pieces (IDEATION-22 2027-01-02a programme TFFNQ, charter v4; frozen at the premise commit).

Ids: D-TFFNQ-P (premise, descriptive), MEC-TFF-AMTIE (primary, mechanical 0.233: the 13-week change in asset managers' long
share of CME Bitcoin open interest co-moves with the 13-week change in BTC_F's 63-day vol-standardised daily beta to NQ_F,
2018-04 .. 2026-06) and, when the premise's holdout power is < 0.5, its IP-1 later read MEC-TFF-AMTIE-L.

Inputs (read-only): data/raw/cftc/gpe5-46if.parquet (CFTC TFF futures-only; CME Bitcoin 133741, Nasdaq mini 209742, E-mini
S&P 500 13874A) through research.cotx_data (weekly_keep, release_date, in_shutdown: FEEDQA's point-in-time rule) and TFFBTC's
frozen reader conventions; data/research/cotx/raw BTC_F / NQ_F / ES_F daily closes through BTCNQ2's frozen btcnq2.data.daily
(common CME trade dates, gaps > 5 days dropped, the expiry-row and next-row returns removed for each future: the yfinance
continuous-contract roll gaps, then z = r / trailing 60-row sd). Outputs go to data/research/tffnq/ (guarded, < 20 MB).
Nothing is downloaded, deleted, started or stopped. SPY / SPYUSDT are excluded (never read).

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
OUT = ROOT / "data" / "research" / "tffnq"
CAP = OUT / "append"
TFF_FILE = ROOT / "data" / "raw" / "cftc" / "gpe5-46if.parquet"
VERSION = "tffnq.v1"
PROGRAMME = "TFFNQ"
SEED = 20270104
CUT = "2026-07-01"                             # research.knowledge_cutoff
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
FETCH_DATE = date(2026, 12, 22)                # data/raw/cftc fetch (FEEDQA): every used report must be released by then

CODE_BTC = "133741"                            # BITCOIN - CHICAGO MERCANTILE EXCHANGE
CODE_NQ = "209742"                             # NASDAQ MINI / NASDAQ-100 STOCK INDEX (MINI) - CME (arm)
CODE_ES = "13874A"                             # E-MINI S&P 500 - CME (arm)
BTCF, NQF, ESF = "BTC_F", "NQ_F", "ES_F"

# ---------------------------------------------------------------------------------------------------- MEC-TFF-AMTIE
# periods by the KNOWN date (release date) of a change's later endpoint, [lo, hi)
PERIODS = {"P1": ("2018-04-01", "2021-01-01"), "P2": ("2021-01-01", "2023-01-01"), "P3": ("2023-01-01", "2024-07-01"),
           "P4": ("2024-07-01", CUT)}
PERIOD_NAMES = {"P1": "2018-04 .. 2020", "P2": "2021-22", "P3": "2023-24H1", "P4": "2024H2-26H1"}
HO = (CUT, "2026-12-22")                       # cotx rows of 2026-12-22 were fetched intraday (BTCNQ2): out
BETA_N = 63                                    # rolling beta window (common CME rows ending on the known date)
BETA_MIN = 50                                  # finite z pairs required in the window
H_DAYS = 91                                    # 13-week change: the usable report 91 days earlier ...
H_TOL = 3                                      # ... within +- 3 days (holiday-week Monday / Wednesday reports)
NW_MAX = 13                                    # Bartlett HAC lag = min(13, max(1, n // 3)) (the overlap of 13-week changes)
N_WORLDS = 400                                 # per null family
SHIFT_MIN = 26                                 # circular-shift worlds: offsets in [26, n - 26] observations
MIN_N = {"pooled": 200, "period": 40, "HO": 15, "L": 30}
SIZE_TOL = 0.06                                # sizes after the lines must be <= this
RHOS = (0.20, 0.30, 0.40)                      # planted correlations (power)
ETF_FROM = "2024-01-11"                        # US spot ETF era (arm)
STEP_DA = 0.20                                 # a one-report |change| of A above this is a step (premise: the BITO launch
                                               # 2021-11-02 and the 2024-09-17 drop; the next largest is 0.115): steps-out arm

# ---------------------------------------------------------------------------------------------------- later read
LATER = ("2027-01-01", "2028-01-01")           # known dates in calendar 2027
LATER_READ = "2028-01-10"
N_LATER = 48                                   # expected 2027 observations (weekly, minus holiday slack)

IDS = ("D-TFFNQ-P", "MEC-TFF-AMTIE", "MEC-TFF-AMTIE-L")
PRIOR = {"MEC-TFF-AMTIE": 0.233, "MEC-TFF-AMTIE-L": 0.233}
FAMILY = "COTR"                                # TFFBTC's registry label; ledger.family_of -> FORECAST (checked in the premise)
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def period_of(ds: str) -> str | None:
    for s, (a, b) in PERIODS.items():
        if a <= ds < b:
            return s
    if HO[0] <= ds < HO[1]:
        return "HO"
    return None


def nw_lag(n: int) -> int:
    return int(min(NW_MAX, max(1, n // 3)))


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tffnq/" not in s + "/" or "/data/lake" in s or "/data/raw" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tffnq/)")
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
    """sha256[:16] of a source file's LF bytes (the code pins)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


PINNED = ("common.py", "data.py", "stats.py", "run.py", "later.py")
INPUTS = ("data/raw/cftc/gpe5-46if.parquet", "data/research/cotx/raw/BTC_F.parquet", "data/research/cotx/raw/NQ_F.parquet",
          "data/research/cotx/raw/ES_F.parquet")
# frozen parent code this programme imports (pins as stored in the parents' premise.json)
PARENT_PINS = {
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
        raise SystemExit("TFFNQ: premise.json missing (run D-TFFNQ-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFFNQ: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    now_p = pins()
    bad = [k for k, v in (pr.get("pins") or {}).items() if now_p.get(k) != v]
    if bad:
        raise SystemExit(f"TFFNQ: pinned code changed since the premise (RB-1): {bad}")
    if parent_pins_now() != PARENT_PINS:
        raise SystemExit("TFFNQ: frozen parent code (tffbtc / btcnq2) changed (RB-1)")
    if check_inputs:
        now_h = input_hashes()
        badh = [k for k, v in (pr.get("inputs") or {}).items() if now_h.get(k) != v]
        if badh:
            raise SystemExit(f"TFFNQ: inputs changed since the premise (RB-1): {badh}")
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
    """Origin copies of the ledger inputs in scratch (env TFFNQ_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("TFFNQ_SCRATCH") or tempfile.gettempdir()) / "tffnq_ledger_root"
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFFNQ",)) -> dict:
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
