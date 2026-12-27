"""METALS common layer (registered 2c6351b, block METALS): paths, segments, the walk-forward gate, calendar conversion
and small statistics. Pure functions except the path constants.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "metals"
SEED = 20261227
REPS, BLOCK = 4000, 20.0
METALS = ("GC", "SI", "HG", "PL", "PA")
COT_METALS = {"GC": "GC=F", "SI": "SI=F", "HG": "HG=F", "PL": "PL=F"}

# stand-alone futures segments (trading days, sqrt 252)
F_IS0, CUT, F_END = pd.Timestamp("2005-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
SUBPERIODS = {"2005-2009": ("2005-01-01", "2009-12-31"), "2010-2014": ("2010-01-01", "2014-12-31"),
              "2015-2019": ("2015-01-01", "2019-12-31"), "2020-2026H1": ("2020-01-01", "2026-06-30")}
# book segments (calendar days, sqrt 365)
B_IS0, B_IS0_ALT, B_END = pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01"), pd.Timestamp("2026-12-22")
FB_IS0 = pd.Timestamp("2006-01-01")
COST_GRID = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
VENUE_MULT = {"CME full-size": 1.0, "CME micro": 3.0, "Bybit XAU/XAG perps": 10.0}
GATE_MIN_ROWS, GATE_P = 504, 0.15
N_TRIALS_PRIOR, N_TRIALS_METALS = 876, 16
FUT = "TRENDSR|FUT|V11_trendonly"
MET = "METALS|MET-SA"
MET_ATTR = "METALS|MET-ATTR"


def nw_t_lag(x: np.ndarray, lag: int = 10) -> tuple[float, float]:
    """Newey-West (Bartlett, fixed lag) t of the mean and its one-sided p (mean > 0)."""
    from scipy.stats import norm

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20 or x.std() == 0:
        return float("nan"), float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    t = x.mean() / math.sqrt(max(v, 1e-300) / n)
    return float(t), float(1 - norm.cdf(t))


def sharpe(x, ppy: float) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * math.sqrt(ppy)) if s > 0 else float("nan")


def gate(r: pd.Series, years: range, min_rows: int = GATE_MIN_ROWS, p_max: float = GATE_P) -> dict[int, bool]:
    """Walk-forward gate on a trading-day stream r (from its first live day): active in year Y iff the rows through
    31 Dec Y-1 number >= min_rows, mean > 0 and one-sided NW (lag 10) p < p_max. Uses past data only."""
    r = r.dropna()
    nz = r[r != 0]
    r = r.loc[nz.index[0]:] if len(nz) else r.iloc[:0]
    out = {}
    for y in years:
        past = r.loc[:pd.Timestamp(f"{y - 1}-12-31")].to_numpy(float)
        if len(past) < min_rows:
            out[y] = False
            continue
        _, p = nw_t_lag(past, 10)
        out[y] = bool(past.mean() > 0 and np.isfinite(p) and p < p_max)
    return out


def gate_mask(index: pd.DatetimeIndex, g: dict[int, bool]) -> pd.Series:
    """Calendar-day 0/1 mask from a year -> active dict (years not in g are inactive)."""
    return pd.Series([1.0 if g.get(d.year, False) else 0.0 for d in index], index=index)


def to_calendar(x: pd.Series, end: pd.Timestamp | None = None) -> pd.Series:
    """Trading-day stream -> calendar days, 0-filled inside its span (the BOOKX FUT convention)."""
    x = x.dropna()
    nz = x[x != 0]
    if len(nz):
        x = x.loc[nz.index[0]:]
    idx = pd.date_range(x.index[0], end or x.index[-1], freq="D")
    return x.reindex(idx).fillna(0.0)


def seg_stats(r: pd.Series, lo, hi, ppy: float = 252.0, nw=None) -> dict:
    from ai_trader.research.trendsr import run as R

    x = r.loc[lo:hi].dropna()
    if len(x) < 20:
        return {"n": int(len(x))}
    t, p = (nw or R.nw_t)(x.to_numpy())
    sd = x.std()
    return {"n": int(len(x)), "sharpe": float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan"), "hac_t": t, "p_pos": p,
            "ann_ret": float(x.mean() * ppy), "ann_vol": float(sd * math.sqrt(ppy))}


def stand_alone(r: pd.Series) -> dict:
    """IS / HO (trading days) plus the four registered sub-periods and a per-year Sharpe table."""
    out = {"llm_in_sample": seg_stats(r, F_IS0, CUT - pd.Timedelta(days=1)), "clean_holdout": seg_stats(r, CUT, F_END)}
    out["subperiods"] = {k: seg_stats(r, a, b) for k, (a, b) in SUBPERIODS.items()}
    yr = r.loc[F_IS0:F_END].dropna()
    out["per_year"] = {int(y): sharpe(g.to_numpy(), 252) for y, g in yr.groupby(yr.index.year)}
    return out


def bh(pvals: dict[str, float], q: float = 0.10) -> dict[str, dict]:
    """Benjamini-Hochberg: adjusted p and rejection at q for each id (NaN p -> not rejected)."""
    items = [(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    m = len(items)
    srt = sorted(items, key=lambda kv: kv[1])
    adj = {}
    run = 1.0
    for i in range(m - 1, -1, -1):
        k, p = srt[i]
        run = min(run, p * m / (i + 1))
        adj[k] = run
    out = {k: {"p": v, "p_bh": adj.get(k, float("nan")), "reject": bool(adj.get(k, 1.0) <= q)} for k, v in pvals.items()}
    return out


def kstar(grid, vals) -> float | None:
    """Smallest cost multiplier at which vals (decreasing in k) reaches 0, by linear interpolation; None if never."""
    g, v = np.asarray(grid, float), np.asarray(vals, float)
    if not np.isfinite(v[0]) or v[0] <= 0:
        return 0.0
    for i in range(1, len(g)):
        if v[i] <= 0:
            return float(g[i - 1] + (g[i] - g[i - 1]) * v[i - 1] / (v[i - 1] - v[i]))
    return None
