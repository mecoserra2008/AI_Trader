"""TFLONG shared pieces (IDEATION-16 2026-12-30e programme 1, charter v4): constants, the NYSE 2000-2027 calendar, guarded
writes, the RB-1 gate, a vectorised stationary / block bootstrap and the captured appends to the shared files.

Ids: D-TFLONG-P (premise outputs), D-ETFOPEN-QA (premise exact check), REP-ONGAP-ETF (primary), MEC-WKGAP-ETF, OSA-TFWIN-FACT
(post hoc re-test), REP-ONGAP-ETF-L and AUD-SIG-TF4H-L (later reads), D-TFWIN-HIT and D-WKND-OPT (exact checks).

Measurement only. Inputs are read-only: yfinance daily OHLC of ETFs (data/research/cotx/raw: dividend- and split-adjusted
OHLC, D-ETFOPEN-QA; data/raw/ext/*_1d.parquet raw OHLC + adj_close), ext 1h / 5m bars (data/raw/ext; tfsessx.data's rules),
the S&P 500 / Nasdaq-100 index dailies (data/raw/ext/IDX_*_1d.parquet; arm), WKCARRY's futures daily frames (through
wkcarry.fut, read-only; D-WKND-OPT) and, for the RB-1 reproductions and the 2027 read of AUD-SIG-TF4H only, the lake through
sessig / tfrisk code. Derived data go to data/research/tflong/ (guarded, < 30 MB). Nothing is downloaded or deleted. config/,
crates/, the lake, desk loops, the engine and pinned / frozen functions (tfsessx, wkcarry, sessig, tfrisk, tflate, janrep) are
imported at most, never edited. SPY / SPYUSDT is excluded everywhere (no file of it is read; the S&P ETF arm is IVV).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tflong"
CAP = OUT / "append"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
EXT = ROOT / "data" / "raw" / "ext"
VERSION = "tflong.v1"
PROGRAMME = "TFLONG"
SEED = 20261616
N_BOOT = 2000
BLOCK = 5.0                                    # stationary day bootstrap: mean block length in trading days (TFSESSX's)
NW_LAG = 5
H1 = 3_600_000
MIN = 60_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")
EXCLUDED = frozenset({"SPY", "SPYUSDT"})

# ----------------------------------------------------------------------------------------------- REP-ONGAP-ETF / MEC-WKGAP-ETF
EQUITY_ETFS = ("IVV", "QQQ", "DIA", "IWM")     # the registered pool (IVV, never SPY)
NONEQ_ETFS = ("TLT", "GLD", "SLV", "USO")      # arm (underlyings trade overnight; stale opens disclosed)
INDEX_ARM = {"SPX": "IDX_SPX_1d.parquet", "NDX": "IDX_NDX_1d.parquet"}   # arm: index opens from 2013 (stale before)
INDEX_FROM = "2013-01-01"
CASH_HOURS = 6.5                               # 09:30-16:00 ET: 'one average cash hour' = mean(oc^2) / 6.5 (PS-1(b) proxy)
EARLY_HOURS = 3.5                              # 09:30-13:00 ET (arm: hours-weighted denominator)
ERAS = {"A": ("2000-01-01", "2013-01-01"), "B": ("2013-01-01", "2025-07-01")}   # llm_in_sample eras (row dates [lo, hi))
GAP_ARM = ("2025-07-01", "2026-07-01")         # rows between era B and the holdout (reported, no verdict weight)
HO = ("2026-07-01", "2026-12-22")              # clean holdout (cotx/raw ends 2026-12-21)
CUT = "2026-07-01"                             # research.knowledge_cutoff
G_BAR = 1.0                                    # REP-ONGAP-ETF: H0 G <= 1
G_EFFECT = 1.5                                 # pre-stated smaller effect
M_BAR = 1.25                                   # MEC-WKGAP-ETF: H0 M <= 1.25
M_EFFECT = 1.6
MIN_DAYS_SEG = 60                              # fewer pooled days in a segment -> inconclusive
MIN_MONDAYS = 100                              # per IS era (pooled ETF-Mondays / 4) -> else inconclusive

# ----------------------------------------------------------------------------------------------- OSA-TFWIN-FACT / D-TFWIN-HIT
WIN_K, WIN_H = 3, 4                            # OSA-TFWIN-FACT: k = 3 house-sigma stops, hit within 4 bars
WIN_RATIO, WIN_UB = 2.0, 3.0                   # supports iff max / min bucket hit ratio < 2 and ub95 < 3 in both arms
FUT_BUCKETS = {"18-21": (18, 19, 20, 21), "22-01": (22, 23, 0, 1), "02-05": (2, 3, 4, 5), "06-09": (6, 7, 8, 9),
               "10-13": (10, 11, 12, 13)}       # origin ET hour buckets (a 4-hour clock window from 14:00-16:00 ET crosses the break)
ETF_BUCKETS = {f"slot{s}": (s,) for s in range(7)}                         # 09:30 .. 15:30 ET origin slots
FACT_IS = ("2024-08-01", "2026-07-01")         # factors fitted on ES / NQ llm_in_sample bars only (TW-1)
HIT_KS = (2, 3, 4)
HIT_HS = (1, 4, 24)
WKND_WS = (3, 5, 7)

# ----------------------------------------------------------------------------------------------- later reads
L_LO, L_HI = "2027-01-04", "2027-06-26"        # REP-ONGAP-ETF-L rows [lo, hi) and AUD-SIG-TF4H-L bar opens
L_READ = "2027-07-06"                          # both refuse before 2027-07-06 00:00 UTC
L_LATEST = "2027-06-25"                        # data-failed (run false) if no row / bar at or after this
L_MIN_DAYS = 60                                # REP-ONGAP-ETF-L: fewer pooled days -> inconclusive (run true)
TF4H_BAR = math.log(1.25)                      # AUD-SIG-TF4H-L: H0 R4 <= 1.25
TF4H_MIN_SYMBOLS = 15

IDS = ("D-TFLONG-P", "D-ETFOPEN-QA", "REP-ONGAP-ETF", "MEC-WKGAP-ETF", "OSA-TFWIN-FACT", "REP-ONGAP-ETF-L", "AUD-SIG-TF4H-L",
       "D-TFWIN-HIT", "D-WKND-OPT")
FAMILY = {"D-TFLONG-P": "data_quality", "D-ETFOPEN-QA": "data_quality", "REP-ONGAP-ETF": "DESKAUD", "MEC-WKGAP-ETF": "DESKAUD",
          "OSA-TFWIN-FACT": "DESKAUD", "REP-ONGAP-ETF-L": "DESKAUD", "AUD-SIG-TF4H-L": "DESKAUD", "D-TFWIN-HIT": "DESKAUD",
          "D-WKND-OPT": "DESKAUD"}
PRIOR = {"REP-ONGAP-ETF": 0.500, "MEC-WKGAP-ETF": 0.260, "OSA-TFWIN-FACT": 0.030, "REP-ONGAP-ETF-L": 0.467, "AUD-SIG-TF4H-L": 0.300}


# ============================================================================ NYSE calendar 2000-2027 (rules + special closures)
def _nth_weekday(y: int, m: int, wd: int, n: int) -> date:
    d = date(y, m, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y: int, m: int, wd: int) -> date:
    d = date(y, m + 1, 1) - timedelta(days=1) if m < 12 else date(y, 12, 31)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return date(y, month, day)


def _observed(d: date, saturday_back: bool = True) -> date | None:
    if d.weekday() == 5:
        return d - timedelta(days=1) if saturday_back else None
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


SPECIAL_CLOSURES = ("2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14", "2004-06-11", "2007-01-02", "2012-10-29", "2012-10-30",
                    "2018-12-05", "2025-01-09")


def nyse_holidays(y0: int = 2000, y1: int = 2027) -> frozenset:
    """NYSE full-day closures by rule (New Year not moved back from a Saturday; MLK from 1998; Juneteenth from 2022) plus the
    special closures (9/11, Reagan, Ford, Sandy, G. H. W. Bush, Carter). Premise check: equal to features.seasonality's list on
    2020-2027, to tfsessx's on 2024-2026, and to the weekdays missing from every equity ETF file 2000-2026."""
    out = set(SPECIAL_CLOSURES)
    for y in range(y0, y1 + 1):
        ds = [_observed(date(y, 1, 1), saturday_back=False), _nth_weekday(y, 1, 0, 3), _nth_weekday(y, 2, 0, 3), _easter(y) - timedelta(days=2),
              _last_weekday(y, 5, 0), _observed(date(y, 7, 4)), _nth_weekday(y, 9, 0, 1), _nth_weekday(y, 11, 3, 4), _observed(date(y, 12, 25))]
        if y >= 2022:
            ds.append(_observed(date(y, 6, 19)))
        out |= {d.isoformat() for d in ds if d is not None}
    return frozenset(x for x in out if y0 <= int(x[:4]) <= y1)


def nyse_early(y0: int = 2000, y1: int = 2027) -> frozenset:
    """13:00 ET closes by rule (arm only; not verifiable on daily bars): July 3 when a Monday-Thursday trading day (and 2002-07-05),
    the day after Thanksgiving, December 24 when a Monday-Thursday trading day. Premise check: equal to tfsessx.common.EARLY on
    2024-2026."""
    hol = nyse_holidays(y0, y1)
    out = {"2002-07-05"} if y0 <= 2002 <= y1 else set()
    for y in range(y0, y1 + 1):
        for d in (date(y, 7, 3), date(y, 12, 24)):
            if d.weekday() <= 3 and d.isoformat() not in hol:
                out.add(d.isoformat())
        out.add((_nth_weekday(y, 11, 3, 4) + timedelta(days=1)).isoformat())
    return frozenset(out)


HOLIDAYS = nyse_holidays()
EARLY = nyse_early()


def nyse_day(ds: str) -> bool:
    return date.fromisoformat(ds).weekday() <= 4 and ds not in HOLIDAYS


def nyse_days(lo: str, hi: str) -> list[str]:
    """NYSE trading days in [lo, hi)."""
    d, e, out = date.fromisoformat(lo), date.fromisoformat(hi), []
    while d < e:
        s = d.isoformat()
        if nyse_day(s):
            out.append(s)
        d += timedelta(days=1)
    return out


def iso_week(ds: str) -> int:
    y, w, _ = date.fromisoformat(ds).isocalendar()
    return y * 100 + w


# ============================================================================ io
def ms_of(s: str) -> int:
    d = datetime.fromisoformat(s)
    d = d if d.tzinfo else d.replace(tzinfo=UTC)
    return int(d.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tflong/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tflong/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFLONG: premise.json missing (run the premise step D-TFLONG-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFLONG: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


# ============================================================================ bootstrap helpers (unit-tested)
def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def q(boot: np.ndarray, a: float) -> float | None:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float(np.quantile(b, a)) if len(b) else None


def p_upper(boot: np.ndarray, point: float, h0: float) -> float:
    """Centred percentile p of H0 theta <= h0: share of centred draws (boot - point + h0) at or above the point."""
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    if not len(b):
        return float("nan")
    return float((np.sum(b - point + h0 >= point) + 1) / (len(b) + 1))


def nw_lrv(z: np.ndarray, lag: int = NW_LAG) -> float:
    z = np.asarray(z, float) - np.mean(z)
    n = len(z)
    v = float(z @ z) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(z[k:] @ z[:-k]) / n
    return v


def stationary_idx(n: int, rng: np.random.Generator, block: float = BLOCK) -> np.ndarray:
    """One circular stationary-bootstrap index vector (Politis-Romano, mean block `block`), vectorised."""
    new = rng.random(n) < 1.0 / block
    new[0] = True
    bid = np.cumsum(new) - 1
    starts = rng.integers(0, n, int(bid[-1]) + 1)
    first = np.flatnonzero(new)
    off = np.arange(n) - first[bid]
    return (starts[bid] + off) % n


def stationary_counts(n: int, n_boot: int, seed: int, block: float = BLOCK) -> np.ndarray:
    """(n_boot x n) float64 day counts of the circular stationary bootstrap."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n))
    for i in range(n_boot):
        w[i] = np.bincount(stationary_idx(n, rng, block), minlength=n)
    return w


def iid_counts(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n))
    for i in range(n_boot):
        w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w


# ============================================================================ origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFLONG",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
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
