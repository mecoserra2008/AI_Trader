"""TFFBTC shared pieces (IDEATION-21 2027-01-01a programme TFFBTC, charter v4; frozen at the premise commit).

Ids: D-TFF-BTC (premise, descriptive), MEC-TFFBTC-BASIS (primary, mechanical 0.26: the weekly change in leveraged money's net
short share of CME Bitcoin open interest moves with the weekly change in the CME annualised basis), OSA-COTR-BTC (X beyond Y
0.02: H-COTR-1's crowding -> against-crowd semivariance design on CME Bitcoin) and, where the premise's holdout power is < 0.5,
their later reads MEC-TFFBTC-BASIS-L / OSA-COTR-BTC-L.

Inputs (read-only): data/raw/cftc/gpe5-46if.parquet (CFTC TFF futures-only, CME Bitcoin code 133741) through
research.cotx_data (cot_frame's field map, release_date, SHUTDOWNS, weekly_keep: FEEDQA's point-in-time rule);
data/research/cotx/raw BTC_F / BTC-USD (yfinance daily); the lake's Bybit BTCUSDT 1h LAST bars through FUTCARRY's frozen
panel (futcarry.data.panel: 15:00 CT settle minute, D-CME-ROLL's validity rule, tau to 16:00 London on the CME last trading
day); casclong/bn1h BTCUSDT through vovrep.data.bn_bars (daily UTC closes from 2021). Outputs go to data/research/tffbtc/
(guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped.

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
OUT = ROOT / "data" / "research" / "tffbtc"
CAP = OUT / "append"
TFF_FILE = ROOT / "data" / "raw" / "cftc" / "gpe5-46if.parquet"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
VERSION = "tffbtc.v1"
PROGRAMME = "TFFBTC"
SEED = 20270103
DAY = 86_400_000
CUT = "2026-07-01"                             # research.knowledge_cutoff
CODE = "133741"                                # BITCOIN - CHICAGO MERCANTILE EXCHANGE (the Micro contract 133742 is not in the file)
AS_OF = datetime(2026, 12, 30, 0, 0, tzinfo=UTC)   # FUTCARRY's frozen lake read time (every lake row known by then)
FETCH_DATE = date(2026, 12, 22)                # data/raw/cftc fetch (FEEDQA): every used report must be released by then

# ---------------------------------------------------------------------------------------------------- MEC-TFFBTC-BASIS
# periods by the report date of a pair's later endpoint, [lo, hi)
PERIODS = {"P1": ("2018-04-01", "2021-01-01"), "P2": ("2021-01-01", "2023-01-01"), "P3": ("2023-01-01", "2024-07-01"),
           "P4": ("2024-07-01", CUT)}
HO = (CUT, "2026-12-23")                       # cotx/raw BTC_F ends 2026-12-22
ETF_FROM = "2024-01-11"                        # US spot ETF era (arm)
BYBIT_FROM = "2020-04-01"                      # from here the spot leg is FUTCARRY's Bybit 1h close at the 15:00 CT settle
TAU_MIN = 7.0                                  # both endpoints need >= 7 days to the CME last trading day (XFUND / FUTCARRY arm)
GAP_DAYS = (5, 16)                             # consecutive usable reports 5 .. 16 days apart (one skipped report) form a pair
B_LOOKBACK = 3                                 # a report date without a valid CME row takes the last valid row <= 3 days earlier
SD_N, SD_MIN = 26, 8                           # vol standardisation: sd of the previous 26 usable pairs (>= 8)
BLOCK = 6                                      # circular block bootstrap block length (weeks)
N_BOOT = 5000                                  # run
N_BOOT_SIM = 1000                              # inside the PS-1(d) worlds
N_WORLDS = 400                                 # per null family
SHIFT_MIN = 8                                  # circular-shift worlds: offsets in [8, n - 8] pairs
MIN_N = {"pooled": 100, "period": 30, "HO": 15}
SIZE_TOL = 0.06                                # a bare-rule size above this -> the studentized design lines decide
RHOS = (0.10, 0.20, 0.30)                      # planted correlations (power)

# ---------------------------------------------------------------------------------------------------- OSA-COTR-BTC
Z_WIN, Z_MIN = 156, 52                         # crowding z over 156 weekly reports (>= 52), cotx features' convention
H_DAYS = 28                                    # next-4-week target on UTC days (crypto trades 7 days)
PAST = {"rs": 28, "short": 7, "long": 84}      # HAR-RS terms (H-COTR-1's 20 / 5 / 60 sessions on 7-day weeks)
EWMA_LAM = 0.97
NW_LAG = 4
COTR_SHIFT_MIN = 26                            # crowding series shifted by >= 26 origins in the null worlds
BN_FROM = "2021-01-01"                         # daily closes from bn1h from here, yfinance BTC-USD before

# ---------------------------------------------------------------------------------------------------- later reads
LATER = ("2027-01-01", "2028-01-01")
LATER_READ = "2028-01-10"

IDS = ("D-TFF-BTC", "MEC-TFFBTC-BASIS", "OSA-COTR-BTC", "MEC-TFFBTC-BASIS-L", "OSA-COTR-BTC-L")
PRIOR = {"MEC-TFFBTC-BASIS": 0.26, "OSA-COTR-BTC": 0.02, "MEC-TFFBTC-BASIS-L": 0.26, "OSA-COTR-BTC-L": 0.02}
FAMILY = "COTR"                                # COTRISK's registry label; ledger.family_of -> FORECAST (checked in the premise)
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def period_of(ds: str) -> str | None:
    for s, (a, b) in PERIODS.items():
        if a <= ds < b:
            return s
    if HO[0] <= ds < HO[1]:
        return "HO"
    return None


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tffbtc/" not in s + "/" or "/data/lake" in s or "/data/raw" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tffbtc/)")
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
INPUTS = ("data/raw/cftc/gpe5-46if.parquet", "data/research/cotx/raw/BTC_F.parquet", "data/research/cotx/raw/BTC-USD.parquet")


def pins() -> dict:
    here = Path(__file__).resolve().parent
    return {f: sha_src(here / f) for f in PINNED}


def input_hashes() -> dict:
    return {rel: sha_file(ROOT / rel) for rel in INPUTS}


def gate(check_inputs: bool = True) -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed, the code pins and input hashes unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFFBTC: premise.json missing (run D-TFF-BTC first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFFBTC: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    now_p = pins()
    bad = [k for k, v in (pr.get("pins") or {}).items() if now_p.get(k) != v]
    if bad:
        raise SystemExit(f"TFFBTC: pinned code changed since the premise (RB-1): {bad}")
    if check_inputs:
        now_h = input_hashes()
        badh = [k for k, v in (pr.get("inputs") or {}).items() if now_h.get(k) != v]
        if badh:
            raise SystemExit(f"TFFBTC: inputs changed since the premise (RB-1): {badh}")
    return pr


def today() -> date:
    return datetime.now(UTC).date()


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env TFFBTC_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("TFFBTC_SCRATCH") or tempfile.gettempdir()) / "tffbtc_ledger_root"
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFFBTC",)) -> dict:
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
