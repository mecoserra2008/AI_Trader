"""SCALE common layer (block SCALE, registered 57a6ed8, research/hypotheses_pending/SCALE.yaml): constants, paths, the
write guard, point-in-time readers (flow_1m by day partition, bars, instruments), and inference helpers (OLS with HC1,
Newey-West, Holm, Sidak, bootstrap percentiles). Pure numpy / polars where possible; unit-tested offline
(tests/test_scale.py).

Derived data go to data/research/scale/ only; the guard refuses data/lake, config and the irreplaceable option history.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "scale"

AS_OF = datetime(2026, 12, 29, 4, 0, tzinfo=UTC)          # registered read stamp
DAY0 = datetime(2026, 11, 7, tzinfo=UTC)                  # first partition day
END = datetime(2026, 12, 28, tzinfo=UTC)                  # event_ts < END (last day 2026-12-27)
SPLIT = datetime(2026, 12, 1, tzinfo=UTC)                 # Part A < SPLIT <= Part B
DUP0, DUP1 = date(2026, 12, 9), date(2026, 12, 18)        # duplicate-collector window (robustness arm drops it)
SEED = 20261229
B_SYM = 2000                                              # symbol bootstrap replicates
MIN_DAY_ROWS = 360
MIN_DAY_DEPTH = 360
MIN_DAY_HRET = 6
MIN_PART_DAYS = 5
R2_MIN, S_LO, S_HI = 0.70, 0.80, 1.25

# the six v1c coins and the LIQPIT Tier-A perps (H-SCALE-2 calibration universe CAL)
COINS6 = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
TIER_A = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "1000PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
          "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPFUNUSDT")
CAL = tuple(dict.fromkeys(COINS6 + TIER_A))
assert len(CAL) == 21

FLOW1M_COLS = ["symbol", "event_ts", "buy_notional", "sell_notional", "mid", "spread_bps", "book_cov", "book_span_bps",
               "depth_bid_25", "depth_ask_25", "depth_bid_100", "depth_ask_100", "known_ts"]


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    s = str(p).replace("\\", "/")
    if "/data/lake" in s or "/config/" in s or "/data/research/options" in s or "deribit_ticks" in s:
        raise PermissionError(f"refusing to write {p}")
    out = OUT.resolve()
    if out not in p.parents and p != out:
        raise PermissionError(f"SCALE writes only under {OUT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1)
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def part_of_day(d: date) -> str:
    return "A" if d < SPLIT.date() else "B"


def days(start: datetime = DAY0, end: datetime = END) -> list[date]:
    out, d = [], start.date()
    while d < end.date():
        out.append(d)
        d += timedelta(days=1)
    return out


# ====================================================================== readers (point in time)
def day_lake(day: date, table: str = "flow_1m", category: str = "linear"):
    """A Lake whose read_asof scans one hive day partition of `table` (same per-key point-in-time pick as the whole glob:
    every writer partitions rows by the UTC date of event_ts)."""
    from ai_trader.storage.lake import Lake

    class _DayLake(Lake):
        def _glob(self, t: str) -> str:
            return (self.root / t / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}").as_posix() + "/*.parquet"

        def has_data(self, t: str) -> bool:
            d = self.root / t / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}"
            return d.is_dir() and any(d.glob("*.parquet"))

    return _DayLake()


def read_flow1m_day(day: date, symbols: list[str] | None = None, as_of: datetime = AS_OF, cols=FLOW1M_COLS) -> pl.DataFrame:
    lk = day_lake(day)
    if not lk.has_data("flow_1m"):
        return pl.DataFrame()
    s = datetime.combine(day, datetime.min.time(), tzinfo=UTC)
    df = lk.read_asof("flow_1m", as_of, symbols=symbols, start=s, end=s + timedelta(days=1),
                      filters={"venue": "bybit", "category": "linear"}, columns=cols)
    if df.height and "known_ts" in df.columns:
        kmax = df["known_ts"].max()
        if kmax is not None:
            kmax = kmax.replace(tzinfo=UTC) if kmax.tzinfo is None else kmax
            if kmax > as_of:
                raise RuntimeError("look-ahead: known_ts > AS_OF")
    return df


def instruments(as_of: datetime = AS_OF) -> pl.DataFrame:
    """Latest linear snapshot per symbol known at as_of: symbol, tick_size, launch_ts, symbol_type."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    df = lk.read_asof("instruments", as_of, filters={"venue": "bybit", "category": "linear"},
                      columns=["symbol", "tick_size", "launch_ts", "symbol_type", "event_ts"])
    return df.sort("event_ts").unique("symbol", keep="last").drop("event_ts")


def bars(symbols: list[str], freq: str, as_of: datetime = AS_OF, start: datetime | None = None) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    return lk.read_asof("bars", as_of, symbols=symbols, start=start, filters={"venue": "bybit", "price_type": "last", "freq": freq},
                        columns=["symbol", "event_ts", "close", "turnover", "known_ts"])


# ====================================================================== inference
def ols(y: np.ndarray, X: np.ndarray) -> dict:
    """OLS with HC1 standard errors. X includes the intercept column."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = (X * e[:, None]).T @ (X * e[:, None])
    V = XtX_inv @ meat @ XtX_inv * (n / max(n - k, 1))
    se = np.sqrt(np.maximum(np.diag(V), 0))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(e @ e) / ss_tot if ss_tot > 0 else float("nan")
    return {"b": b, "se": se, "r2": r2, "n": n, "resid_sd": float(np.sqrt(e @ e / max(n - k, 1)))}


def oos_r2(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = float(((y - y.mean()) ** 2).sum())
    return 1 - float(((y - yhat) ** 2).sum()) / ss if ss > 0 else float("nan")


def calib_slope(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float]:
    r = ols(y, np.column_stack([np.ones(len(yhat)), yhat]))
    return float(r["b"][1]), float(r["se"][1])


def nw_var(x: np.ndarray, lag: int) -> float:
    """Bartlett long-run variance of the mean's numerator (divisor n)."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v)


def nw_mean(x: np.ndarray, lag: int) -> dict:
    from scipy.stats import norm

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": None, "se": None, "t": None}
    se = math.sqrt(nw_var(x, lag) / n)
    t = float(x.mean() / se) if se > 0 else float("nan")
    return {"n": n, "mean": float(x.mean()), "se": se, "t": t, "p_gt0": float(1 - norm.cdf(t)), "p_lt0": float(norm.cdf(t))}


def nw_ols(y: np.ndarray, X: np.ndarray, lag: int) -> dict:
    """OLS with Newey-West (Bartlett) HAC standard errors; rows in time order."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, min(lag, n - 1) + 1):
        w = 1 - L / (lag + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * (n / max(n - k, 1))
    return {"b": b, "se": np.sqrt(np.maximum(np.diag(V), 0)), "n": n}


def holm(p: dict) -> dict:
    items = sorted([(v, k) for k, v in p.items() if v is not None])
    m = len(items)
    o, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p: float | None, n: int) -> float | None:
    if p is None:
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** n)


def pct(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")


def stationary_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (circular)."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    starts = rng.random(n) < p
    new = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = new[t] if starts[t] else (idx[t - 1] + 1) % n
    return idx


def sharpe(r: np.ndarray, ann: float = 365.0) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ann)) if sd > 0 else float("nan")
