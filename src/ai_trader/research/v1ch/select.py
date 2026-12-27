"""V1CH point-in-time coin selection rules and random sets (D-V1CH-1 / -2, registered 7653dfc).

Every decision for the period starting on rebalance day d uses rows <= d - 1 only (30-day median turnover where warm, the
coin's first bar day, its own unmasked stream). Eligible = median turnover >= USD 20m AND warm (>= 271 daily bars).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from ai_trader.research.v1ch import common as V

HALF = tuple(pd.Timestamp(f"{y}-{m:02d}-01") for y in range(2021, 2027) for m in (1, 7))
YEAR = tuple(pd.Timestamp(f"{y}-01-01") for y in range(2021, 2027))


def eligible_at(med: pd.DataFrame, d: pd.Timestamp) -> pd.Series:
    """Median turnover of the eligible coins on the day before d (NaN / below floor dropped)."""
    row = med.loc[:d - pd.Timedelta(days=1)]
    if row.empty:
        return pd.Series(dtype=float)
    r = row.iloc[-1]
    return r[r >= V.FLOOR]


def _mask(index: pd.DatetimeIndex, coins, sets: dict[pd.Timestamp, list[str]]) -> pd.DataFrame:
    A = pd.DataFrame(False, index=index, columns=list(coins))
    ds = sorted(sets)
    for i, d in enumerate(ds):
        hi = ds[i + 1] - pd.Timedelta(days=1) if i + 1 < len(ds) else index[-1]
        if sets[d]:
            A.loc[d:hi, sets[d]] = True
    return A


def liq_sets(med: pd.DataFrame, dates=HALF, n: int = V.N_SLOTS, first_bar: dict | None = None, min_age: int = 0) -> dict:
    out = {}
    for d in dates:
        e = eligible_at(med, d)
        if min_age and first_bar is not None:
            ref = (d - pd.Timedelta(days=1) - pd.Timestamp("1970-01-01")).days
            e = e[[ref - first_bar.get(c, ref) >= min_age for c in e.index]]
        out[d] = list(e.sort_values(ascending=False, kind="mergesort").index[:n])
    return out


def perf_sets(med: pd.DataFrame, S: pd.DataFrame, dates=HALF, n: int = V.N_SLOTS, win: int = 365, min_obs: int = 180) -> dict:
    """Top-n eligible coins by trailing `win`-day Sharpe of their own unmasked stream (>= min_obs non-NaN days), filled by
    liquidity rank when fewer qualify."""
    out = {}
    for d in dates:
        e = eligible_at(med, d)
        hist = S.loc[d - pd.Timedelta(days=win):d - pd.Timedelta(days=1), [c for c in e.index if c in S.columns]]
        ok = hist.notna().sum() >= min_obs
        h = hist.loc[:, ok]
        sd = h.std(ddof=1)
        sr = (h.mean() / sd.where(sd > 0) * math.sqrt(365)).dropna().sort_values(ascending=False, kind="mergesort")
        pick = list(sr.index[:n])
        if len(pick) < n:
            pick += [c for c in e.sort_values(ascending=False, kind="mergesort").index if c not in pick][: n - len(pick)]
        out[d] = pick
    return out


def random_sets(med: pd.DataFrame, rng: np.random.Generator, dates=YEAR, n: int = V.N_SLOTS) -> dict:
    out = {}
    for d in dates:
        pool = list(eligible_at(med, d).index)
        out[d] = list(rng.choice(pool, size=min(n, len(pool)), replace=False)) if pool else []
    return out


def switches(sets: dict) -> dict:
    ds = sorted(sets)
    out = {}
    for a, b in itertools.pairwise(ds):
        out[str(b.date())] = len(set(sets[b]) - set(sets[a]))
    return out


def mask(index, coins, sets) -> pd.DataFrame:
    return _mask(index, coins, sets)


def six_mask(index, coins) -> pd.DataFrame:
    A = pd.DataFrame(False, index=index, columns=list(coins))
    A.loc[:, [c for c in V.COINS6 if c in A.columns]] = True
    return A
