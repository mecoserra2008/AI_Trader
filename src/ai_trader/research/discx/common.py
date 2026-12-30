"""DISCX shared pieces (IDEATION-18 2026-12-30g programme 1, charter v4): constants, clocks, guarded writes, the RB-1 gate,
the day / week bootstraps and the captured appends to the shared files.

Ids: D-DISCX-P (premise outputs and exact checks), REP-TFDISC-ES (primary), MEC-NQDISC-NVDA, MEC-TFDISC-MON-ES,
REP-TFDISC-ES-L (later read, 2027 H1).

Measurement only. Inputs are read-only: data/raw/ext/{ES_F,NQ_F}_1h.parquet (yfinance continuous front month, 2024-08-01 ..
2026-12-22) and {ES_F,NQ_F}_5m.parquet (premise ceiling only), {IVV,QQQ}_1d.parquet (raw official open / close and adj_close),
{IVV,QQQ,NVDA,TQQQ}_1h.parquet (09:30 bar open / 15:30 bar close), manifest.json (fetch times); for the RB-1 reproductions
only, TFALLOW's frozen code (lake QQQUSDT 1h bars at TFALLOW's fixed as_of) and TFSESSX's frozen futures QA. Derived data go
to data/research/discx/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the
engine and pinned / frozen functions (tfallow, tfsessx, tflong) are imported at most, never edited. SPY / SPYUSDT is excluded
everywhere (no file of it is read).

Two IS years only: the ES / NQ 1h files start 2024-08-01 (yfinance keeps 730 days of 1h), so the 'cross-regime' reach is
2024-08 .. 2026-06 (two years incl. the April 2025 shock), not a pre-2024 regime (IDEATION-18 data gap 1).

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
OUT = ROOT / "data" / "research" / "discx"
CAP = OUT / "append"
EXT = ROOT / "data" / "raw" / "ext"
VERSION = "discx.v1"
PROGRAMME = "DISCX"
SEED = 20261890
H1 = 3_600_000
MIN = 60_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
CUT = "2026-07-01"                              # research.knowledge_cutoff

# ------------------------------------------------------------------------------------------------------------ REP-TFDISC-ES
PAIRS = (("IVV", "ES_F"), ("QQQ", "NQ_F"))      # ETF (ext raw 1d) on its index future (ext 1h), pooled
MANIFEST_KEY = {"ES_F": "ES=F|1h", "NQ_F": "NQ=F|1h", "IVV": "IVV|1d", "QQQ": "QQQ|1d", "IVV_1h": "IVV|1h", "QQQ_1h": "QQQ|1h",
                "NVDA_1h": "NVDA|1h", "TQQQ_1h": "TQQQ|1h"}
SEGS = {"Y1": ("2024-07-01", "2025-07-01"),     # llm_in_sample year 1 (ETF row dates [lo, hi); futures from 2024-08-01)
        "Y2": ("2025-07-01", "2026-07-01"),     # llm_in_sample year 2
        "HO": ("2026-07-01", "2026-12-23")}     # clean_holdout (the 2026-12-22 rows are partial at the fetch and drop out)
IS_SEGS = ("Y1", "Y2")
FUT_TO = (9, 0)                                 # futures price 'before the open': close of the 1h bar opening 08:00 ET
FUT_FROM_BAR = 15                               # the previous close: close of the bar opening 15:00 ET (= 16:00 ET)
B_LO, B_HI = 0.85, 1.15                         # slope band: bootstrap 5th and 95th percentiles inside (TOST at 5 % each side)
R2_BAR = 0.70                                   # R^2 lb95 (bootstrap 5th percentile) >= 0.70
N_BOOT = 2000
N_CAL = 2000                                    # design-null draws per threshold (stats.disc_cal / mon_cal)
N_CAL_SIM = 500                                 # design-null draws per threshold inside the PS-1(d) loops
BLOCK = 5.0                                     # stationary day bootstrap, mean block 5 trading days
MIN_DAYS = 60                                   # fewer days in a segment -> inconclusive
NW_LAG = 5
KS, HS = (2, 3), (1, 4)                         # allowance grid sqrt(1 + G / (k^2 H))
CASH_HOURS = 6.5

# ------------------------------------------------------------------------------------------------------------ MEC-NQDISC-NVDA
NVDA = ("NVDA", "NQ_F")
NVDA_CTRL = ("TQQQ", "NQ_F")                    # fully discoverable control (reported)
BETA_N = 60                                     # trailing open-to-open returns for b_hat (ending at the previous NYSE day's open)
BETA_MIN = 40                                   # fewer usable returns in the window -> no b_hat (row out)
G_H0, G_H1 = 1.0, 1.5                           # H0 G_res_idio <= 1.0 / H1 >= 1.5 with lb90 > 1.0
DROP_TOP = 4                                    # arm: drop the four largest |g_res| nights per segment

# ------------------------------------------------------------------------------------------------------------ MEC-TFDISC-MON-ES
MON_MARGIN = -0.05                              # TOST-style: lb90 of R^2_Mon - R^2_TueFri > -0.05
MIN_MONDAYS = 30                                # fewer Mondays in a segment -> inconclusive

# ------------------------------------------------------------------------------------------------------------ later read
L_LO, L_HI = "2027-01-04", "2027-06-26"         # REP-TFDISC-ES-L ETF rows [lo, hi)
L_READ = "2027-07-06"                           # refuses before 2027-07-06 00:00 UTC
L_LATEST = "2027-06-25"                         # data-failed (run false) without an ETF row / a futures 08:00 ET bar on this date or later
L_MIN_DAYS = 40

IDS = ("D-DISCX-P", "REP-TFDISC-ES", "MEC-NQDISC-NVDA", "MEC-TFDISC-MON-ES", "REP-TFDISC-ES-L")
FAMILY = {"D-DISCX-P": "DESKAUD", "REP-TFDISC-ES": "DESKAUD", "MEC-NQDISC-NVDA": "DESKAUD", "MEC-TFDISC-MON-ES": "DESKAUD",
          "REP-TFDISC-ES-L": "DESKAUD"}
PRIOR = {"REP-TFDISC-ES": 0.500, "MEC-NQDISC-NVDA": 0.260, "MEC-TFDISC-MON-ES": 0.260, "REP-TFDISC-ES-L": 0.500}
PRIMARY = ("REP-TFDISC-ES", "MEC-NQDISC-NVDA", "MEC-TFDISC-MON-ES")


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


# ============================================================================ clocks
def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def et_ms(ds: str, hh: int, mm: int = 0) -> int:
    """UTC ms of the ET wall-clock time hh:mm on the ET date ds (DST-correct)."""
    d = date.fromisoformat(ds)
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY).timestamp() * 1000)


def et_date(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).astimezone(NY).date().isoformat()


def add_days(ds: str, n: int) -> str:
    return (date.fromisoformat(ds) + timedelta(days=n)).isoformat()


def seg_of(ds: str) -> str | None:
    for s, (lo, hi) in SEGS.items():
        if lo <= ds < hi:
            return s
    return None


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
    if "/data/research/discx/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/discx/)")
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
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("DISCX: premise.json missing (run the premise step D-DISCX-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"DISCX: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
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


# ============================================================================ bootstrap helpers (unit-tested)
def q(boot, a: float) -> float | None:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float(np.quantile(b, a)) if len(b) else None


def p_le(boot, h0: float) -> float:
    """Bootstrap share at or below h0 with the +1 correction: (1 + #{x* <= h0}) / (B + 1)."""
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float((1 + np.sum(b <= h0)) / (len(b) + 1))


def p_ge(boot, h0: float) -> float:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float((1 + np.sum(b >= h0)) / (len(b) + 1))


def day_counts(n_days: int, n_boot: int, seed: int, block: float = BLOCK) -> np.ndarray:
    """(n_boot x n_days) multiplicities of the circular stationary day bootstrap (tfallow.common.stationary_counts, frozen)."""
    from ai_trader.research.tfallow import common as TA

    return TA.stationary_counts(n_days, n_boot, seed, block)


def iid_counts(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot x n) multiplicities of an iid bootstrap (clusters resampled with replacement)."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n))
    for i in range(n_boot):
        w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w


def t4(rng: np.random.Generator, shape) -> np.ndarray:
    """Student-t(4) draws scaled to unit variance."""
    return rng.standard_t(4, shape) / math.sqrt(2.0)


def nw_lrv(z: np.ndarray, lag: int = NW_LAG) -> float:
    z = np.asarray(z, float) - np.mean(z)
    n = len(z)
    v = float(z @ z) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(z[k:] @ z[:-k]) / n
    return v


# ============================================================================ origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("DISCX",)) -> dict:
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
