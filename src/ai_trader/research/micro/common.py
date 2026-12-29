"""MICRO common layer (block MICRO, registered 82a5790): constants, paths, guarded writes, inference helpers and the block
verdict rule. Pure numpy / polars; unit-tested offline (tests/test_micro.py).

Derived data go to data/research/micro/ (3 s cache f3/, per-book event files events/) and machine outputs to
scratchpad/micro/. The guard refuses data/lake, config/ and the irreplaceable option / tick history.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.liqpit.common import holm, nw_var, sidak  # noqa: F401 (re-exported; LIQPIT conventions)

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "research" / "micro"
F3 = DATA / "f3"
EV = DATA / "events"
OUT = ROOT / "scratchpad" / "micro" / "out"
CAP = ROOT / "scratchpad" / "micro" / "diary"

AS_OF = datetime(2026, 12, 29, 5, 30, tzinfo=UTC)          # registered read time
DAY0 = datetime(2026, 11, 7, tzinfo=UTC)
END = datetime(2026, 12, 29, tzinfo=UTC)                   # event_ts < END
SPLIT = datetime(2026, 12, 1, tzinfo=UTC)                  # Part A < SPLIT <= Part B
DUP0, DUP1 = datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 19, tzinfo=UTC)
S3 = 3_000
MS_H = 3_600_000
SEED = 20261229
LATE_S = 63.0                                              # late = known_ts > event_ts + 63 s

SECONDARIES = ("H-MIN-1a", "H-MIN-1s", "H-MIN-2", "H-MIN-4", "H-L2-MKH", "H-L2-OFIX")
FAMILY = {"D-MICRO-0": "OTHER", "H-MIN-1": "TREND_OVERLAY", "H-MIN-1a": "TREND_OVERLAY", "H-MIN-1s": "TREND_OVERLAY",
          "H-MIN-2": "MM", "H-L2-MKH": "MM", "H-MIN-4": "RV", "H-L2-OFIX": "FORECAST"}

SPOT = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
        "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPUSDT")
PERP_OF = {s: s for s in SPOT} | {"PEPEUSDT": "1000PEPEUSDT", "PUMPUSDT": "PUMPFUNUSDT"}
TIER_A = tuple(PERP_OF[s] for s in SPOT)
MIN4_PAIRS = ("AAVEUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "ENAUSDT", "ETHUSDT", "HYPEUSDT", "LINKUSDT", "NEARUSDT",
              "SOLUSDT", "SUIUSDT", "UNIUSDT", "XAUTUSDT", "XRPUSDT")
HORIZONS = {3: 1, 15: 5, 30: 10, 60: 20, 120: 40, 300: 100, 600: 200, 900: 300, 1800: 600, 3600: 1200}   # seconds: candles
CRYPTO_TYPES = ("", "innovation")                           # H-MIN-1 crypto rule (symbol_type)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(SPLIT), "A", "B")


def in_dup(t_ms) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    return (t >= ms(DUP0)) & (t < ms(DUP1))


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "deribit_ticks" in s or "/config/" in s:
        raise PermissionError(f"refusing to write {p}")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ====================================================================== inference
def roll_stats(x: np.ndarray, w: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean / sd over x[t-w .. t-1] (NaN ignored), NaN when fewer than min_n valid (untested2.flow3s.roll_stats)."""
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    c1 = np.r_[0.0, np.cumsum(v)]
    c2 = np.r_[0.0, np.cumsum(v * v)]
    cn = np.r_[0, np.cumsum(ok)]
    n = len(x)
    i = np.arange(n)
    a = np.maximum(i - w, 0)
    k = cn[i] - cn[a]
    s1 = c1[i] - c1[a]
    s2 = c2[i] - c2[a]
    with np.errstate(all="ignore"):
        mu = s1 / k
        var = (s2 - k * mu * mu) / (k - 1)
    sd = np.sqrt(np.maximum(var, 0))
    bad = k < min_n
    return np.where(bad, np.nan, mu), np.where(bad, np.nan, sd)


def nw_test(x: np.ndarray, lag: int, mu0: float = 0.0, tdist: bool = False) -> dict:
    """Mean of x against mu0 with a Newey-West SE; one-sided p for mean > mu0 (p_gt) and mean < mu0 (p_lt)."""
    from scipy.stats import norm
    from scipy.stats import t as tt

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"n": int(n), "mean": None, "se": None, "t": None, "p_gt": None, "p_lt": None, "lag": lag}
    v = nw_var(x, lag)
    se = math.sqrt(v / n) if v > 0 else float("nan")
    t = (x.mean() - mu0) / se if se and se > 0 else float("nan")
    cdf = (lambda z: tt.cdf(z, n - 1)) if tdist else norm.cdf
    return {"n": int(n), "mean": float(x.mean()), "se": float(se), "t": float(t), "p_gt": float(1 - cdf(t)),
            "p_lt": float(cdf(t)), "lag": lag, "mu0": mu0, "dist": "t(n-1)" if tdist else "normal"}


def part_verdict(p_dir: float | None, p_opp: float | None, p_adj: float | None = None) -> str:
    """Block rule per part, oriented on the registered direction: supports iff (adjusted) one-sided p in the registered
    direction < 0.05; contradicts iff the raw one-sided p in the opposite direction < 0.05."""
    if p_dir is None:
        return "inconclusive"
    pa = p_dir if p_adj is None else p_adj
    if pa < 0.05:
        return "supports"
    if p_opp is not None and p_opp < 0.05:
        return "contradicts"
    return "inconclusive"


def overall(*vs: str) -> str:
    if vs and all(v == "supports" for v in vs):
        return "supports"
    if "contradicts" in vs:
        return "contradicts"
    return "inconclusive"


def sidak_n(p: float | None, family: str) -> dict:
    from ai_trader.research import ledger as L

    n_f = L.n_trials(family) if family not in ("OTHER",) else L.n_trials("OTHER")
    n_p = L.n_trials("PROGRAM")
    return {"N_family": n_f, "family": family, "N_program": n_p, "p_sidak_family": sidak(p, n_f),
            "p_sidak_program": sidak(p, n_p)}


# ====================================================================== diary (own appended bytes captured for the commit)
def diary(kind: str, title: str, body: str, hyps=(), tags=("MICRO",)) -> dict:
    """ai_trader.research.diary.entry plus a copy of exactly the appended bytes under scratchpad/micro/diary/."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    CAP.mkdir(parents=True, exist_ok=True)
    with md.open("rb") as f:
        f.seek(s_md)
        with (CAP / f"{md.name}.append").open("ab") as g:
            g.write(f.read())
    with ix.open("rb") as f:
        f.seek(s_ix)
        with (CAP / "index.jsonl.append").open("ab") as g:
            g.write(f.read())
    return row


def record(hid: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    """hypotheses.record(clean_holdout) plus a copy of the appended line under scratchpad/micro/results.append."""
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("programme", "MICRO")
    seg = "pooled" if hid.startswith("D-") else "clean_holdout"
    row = H.record(hid, seg, verdict, m, note=note, data=data)
    CAP.mkdir(parents=True, exist_ok=True)
    with p.open("rb") as f:
        f.seek(s0)
        with (CAP / "results.append").open("ab") as g:
            g.write(f.read())
    return row
