"""TFALLOW shared pieces (IDEATION-17 2026-12-30f programme 4, charter v4): constants, clocks, guarded writes, the RB-1 gate,
the stationary day bootstrap, HAC helpers and the captured appends to the shared files.

Ids: D-TFALLOW-P (premise outputs), D-TFPERP-ALIGN (premise exact check: perp vs ETF clocks), MEC-TFPERP-DISC (primary),
OSA-GTRAIL-ETF, MEC-TFPERP-DISC-L (later read, 2027 H1).

Measurement only. Inputs are read-only: the lake's Bybit 1h last-price bars of QQQUSDT / IWMUSDT / TLTUSDT / NVDAUSDT
(Lake.read_asof at a fixed as_of), the eq/klines 1h perp files (data/research/eq/klines/1h; they stop 2026-12-01), the
lake's flow_3s candles of QQQUSDT (perp-only premise counts and a reported arm), the ext raw ETF bars (data/raw/ext: QQQ 1d /
1h, NVDA 1h; NQ_F 5m for the pre-open ceiling), the adjusted ETF dailies (data/research/cotx/raw through tflong.data, frozen
at 76bfa6a) and, for the RB-1 reproductions only, the TFLONG code. Derived data go to data/research/tfallow/ (guarded,
< 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine and pinned / frozen functions
(tflong, tfrisk, relgap) are imported at most, never edited. SPY / SPYUSDT is excluded everywhere (no file of it is read).

Single regime: the stock / ETF perps list 2026-05 (QQQ / NVDA) and 2026-11-05 in the lake (IWM / TLT); the eq/klines 1h
files stopped updating on 2026-12-01. Every perp statistic here is one regime; its pass is provisional until the 2027 read.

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
OUT = ROOT / "data" / "research" / "tfallow"
CAP = OUT / "append"
EXT = ROOT / "data" / "raw" / "ext"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
EQK = ROOT / "data" / "research" / "eq" / "klines" / "1h"
FLOW = ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
VERSION = "tfallow.v1"
PROGRAMME = "TFALLOW"
SEED = 20261740
H1 = 3_600_000
MIN = 60_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")
EXCLUDED = frozenset({"SPY", "SPYUSDT"})


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


AS_OF = ms(2026, 12, 30, 12, 0)                # fixed lake as_of for the premise and the run (known_ts <= as_of)
CUT = "2026-07-01"                             # research.knowledge_cutoff

# ------------------------------------------------------------------------------------------------------------ MEC-TFPERP-DISC
PAIR = ("QQQ", "QQQUSDT")                      # registered pair: ext raw QQQ 1d (official open / close) vs Bybit QQQUSDT 1h
ARM_PAIRS = {"IWM": "IWMUSDT", "TLT": "TLTUSDT", "NVDA": "NVDAUSDT"}   # reported arms (IWM / TLT on cotx adjusted dailies; NVDA ext 1h)
SEGS = {"IS": ("2026-05-07", "2026-07-01"),    # llm_in_sample (ETF row dates [lo, hi)); the perp's first full day is 05-07
        "HO": ("2026-07-01", "2026-12-23")}    # clean_holdout (ext QQQ ends 2026-12-22)
ARM_SEGS = {"A": ("2026-05-07", "2026-09-01"), "B": ("2026-09-01", "2026-12-23"),       # the ideation's parts (reported)
            "HO1": ("2026-07-01", "2026-10-01"), "HO2": ("2026-10-01", "2026-12-23")}
PERP_TO = (9, 0)                               # the perp price 'before the open': the 1h bar closing 09:00 ET (PS-1(b) proxy)
B_LO, B_HI = 0.8, 1.2                          # slope band (TOST at 90 %: the bootstrap 5th / 95th percentiles inside)
R2_BAR = 0.6                                   # H1: R^2 >= 0.6 (calibrated: R^2 above the design-null q95 at population R^2 0.6)
R2_CONTRA = 0.4                                # contradicts iff R^2 below the design-null q05 at 0.4 (or b outside the band)
R2_EFFECT = 0.7                                # pre-stated effect
N_BOOT = 2000
N_CAL = 2000                                   # design-null draws per threshold (stats.disc_cal)
SCALE_K = 5                                    # local scale of the simulator: centred RMS of x over +-5 rows
N_SIM = 300                                    # PS-1(d) draws per DISC scenario (premise)
N_CAL_SIM = 1000                               # design-null draws per threshold inside the PS-1(d) loop
N_SIM_GT = 500                                 # PS-1(d) draws per GTRAIL scenario
BLOCK = 5.0                                    # stationary day bootstrap, mean block 5 trading days
MIN_DAYS = 25                                  # fewer rows in a segment -> inconclusive
NW_LAG = 5
KS, HS = (2, 3), (1, 4)                        # allowance grid sqrt(1 + G / (k^2 H))
CASH_HOURS = 6.5

# ------------------------------------------------------------------------------------------------------------ OSA-GTRAIL-ETF
GT_ETFS = ("IVV", "QQQ", "DIA", "IWM")         # TFLONG's pool (IVV, never SPY)
GT_TRAIL = 252                                 # trailing window (used NYSE days before the quarter's first day)
GT_SEGS = {"A": ("2001-01-01", "2013-01-01"), "B": ("2013-01-01", "2025-07-01"),      # llm_in_sample eras (quarter starts)
           "gap": ("2025-07-01", "2026-07-01"), "HO": ("2026-07-01", "2026-12-22")}   # gap reported; HO reported (2 quarters)
GT_BAND = (math.log(0.8), math.log(1.25))
GT_LAG = 4                                     # NW lag for quarter series (a 252-day window spans 4 quarters)
GT_DM_ALPHA = 0.10
GT_MIN_DAYS_Q = 40                             # a quarter with fewer used days is dropped (the 2026 Q4 holdout quarter has 56)
GT_MIN_Q = 20                                  # fewer quarters in an era -> inconclusive

# ------------------------------------------------------------------------------------------------------------ later read
L_LO, L_HI = "2027-01-04", "2027-06-26"        # MEC-TFPERP-DISC-L ETF rows [lo, hi)
L_READ = "2027-07-06"                          # refuses before 2027-07-06 00:00 UTC
L_LATEST = "2027-06-25"                        # data-failed (run false) without an ETF row / perp bar on or after this date
L_MIN_DAYS = 40

IDS = ("D-TFALLOW-P", "D-TFPERP-ALIGN", "MEC-TFPERP-DISC", "OSA-GTRAIL-ETF", "MEC-TFPERP-DISC-L")
FAMILY = {"D-TFALLOW-P": "data_quality", "D-TFPERP-ALIGN": "data_quality", "MEC-TFPERP-DISC": "DESKAUD", "OSA-GTRAIL-ETF": "DESKAUD",
          "MEC-TFPERP-DISC-L": "DESKAUD"}
PRIOR = {"MEC-TFPERP-DISC": 0.260, "OSA-GTRAIL-ETF": 0.200, "MEC-TFPERP-DISC-L": 0.260}


# ============================================================================ clocks
def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def et_ms(ds: str, hh: int, mm: int = 0) -> int:
    """UTC ms of the ET wall-clock time hh:mm on the ET date ds (DST-correct)."""
    d = date.fromisoformat(ds)
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY).timestamp() * 1000)


def et_date(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).astimezone(NY).date().isoformat()


def close_hm(ds: str) -> tuple[int, int]:
    """The NYSE close on ds: 13:00 ET on early-close days (tflong.common.EARLY), else 16:00 ET."""
    from ai_trader.research.tflong import common as TC

    return (13, 0) if ds in TC.EARLY else (16, 0)


def quarter_of(ds: str) -> str:
    return f"{ds[:4]}Q{(int(ds[5:7]) - 1) // 3 + 1}"


def quarter_start(qs: str) -> str:
    return f"{qs[:4]}-{3 * (int(qs[-1]) - 1) + 1:02d}-01"


def add_days(ds: str, n: int) -> str:
    return (date.fromisoformat(ds) + timedelta(days=n)).isoformat()


# ============================================================================ io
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
    if "/data/research/tfallow/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tfallow/)")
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
        raise SystemExit("TFALLOW: premise.json missing (run the premise step D-TFALLOW-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFALLOW: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def holm(p: dict) -> dict:
    ks = sorted((k for k in p if p[k] is not None), key=lambda k: p[k])
    m, out, run = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * float(p[k])))
        out[k] = run
    return out


# ============================================================================ statistics helpers (unit-tested)
def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def norm_cdf(z: float) -> float:
    return 1.0 - norm_sf(z)


def q(boot: np.ndarray, a: float) -> float | None:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float(np.quantile(b, a)) if len(b) else None


def nw_lrv(z: np.ndarray, lag: int = NW_LAG) -> float:
    """Newey-West (Bartlett) long-run variance of z (demeaned)."""
    z = np.asarray(z, float) - np.mean(z)
    n = len(z)
    v = float(z @ z) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(z[k:] @ z[:-k]) / n
    return v


def stationary_idx(n: int, rng: np.random.Generator, block: float = BLOCK) -> np.ndarray:
    """One circular stationary-bootstrap index vector (Politis-Romano, mean block `block`)."""
    new = rng.random(n) < 1.0 / block
    new[0] = True
    bid = np.cumsum(new) - 1
    starts = rng.integers(0, n, int(bid[-1]) + 1)
    first = np.flatnonzero(new)
    off = np.arange(n) - first[bid]
    return (starts[bid] + off) % n


def stationary_counts(n: int, n_boot: int, seed: int, block: float = BLOCK) -> np.ndarray:
    """(n_boot x n) float64 day multiplicities of the circular stationary bootstrap."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n))
    for i in range(n_boot):
        w[i] = np.bincount(stationary_idx(n, rng, block), minlength=n)
    return w


def t4(rng: np.random.Generator, shape) -> np.ndarray:
    """Student-t(4) draws scaled to unit variance."""
    return rng.standard_t(4, shape) / math.sqrt(2.0)


# ============================================================================ origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFALLOW",)) -> dict:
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
