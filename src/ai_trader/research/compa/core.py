"""COMPA shared core: the futures panel (TRENDSR roll_frame 'cal'), classes, ex-ante vol, cost fractions and a daily
weight simulator. Block COMPA (research/hypotheses_pending/COMPA.yaml, commit 7d2be92).

Simulator convention (registered): weights decided at close t with data <= t earn r_{t+1}; costs are charged at close t on
|w_t - w_{t-1}| x c_t, plus 2 |w_{t-1}| c_t on each tier-F rollcost day t (the position held over the roll).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.trendsr import data as D

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "compa"
CUT = pd.Timestamp("2026-07-01")
SEED = 20261224
CLASSES = {
    "FX": ["6A", "6B", "6C", "6E", "6J", "6M", "6N", "6S"],
    "Bond": ["ZT", "ZF", "ZN", "ZB", "UB"],
    "Equity": ["ES", "NQ", "RTY", "NIY", "FESX9", "FDAX9", "LFT9", "HSI", "YAP4", "SXF"],
    "Commodity": ["CL", "BRN", "RB", "HO", "NG", "GC", "SI", "HG", "PL", "PA", "ZC", "ZS", "ZL", "ZM", "ZW", "KC", "SB",
                  "LE", "HE", "GF"],
}
COMMISSION = 2.50


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    codes: list
    cls: np.ndarray        # class label per column
    R: np.ndarray          # daily simple returns (roll-cleaned), 0 where no bar
    has: np.ndarray        # bar present
    raw: np.ndarray        # raw close (ffilled)
    sig: np.ndarray        # ex-ante daily vol at close t (EWMA span 60, min 40)
    cost: np.ndarray       # per-side cost fraction of notional at close t
    roll: np.ndarray       # rollcost day flags


def _fx(ccy: str, idx: pd.DatetimeIndex) -> np.ndarray:
    if ccy == "USD":
        return np.ones(len(idx))
    s = D.fx_series(ccy)
    if s is None:
        return np.ones(len(idx))
    s = s.copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(idx).ffill().bfill().to_numpy(float)


@lru_cache(maxsize=8)
def panel(codes: tuple | None = None) -> Panel:
    codes = codes or tuple(c for v in CLASSES.values() for c in v)
    frames, ok = {}, []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for c in codes:
            f = D.roll_frame(c, "cal")
            if f is None or len(f) < 300:
                continue
            f = f.copy()
            f.index = pd.to_datetime(f.index).tz_localize(None).normalize()
            f = f[~f.index.duplicated(keep="last")]
            frames[c] = f
            ok.append(c)
    grid = pd.DatetimeIndex(sorted(set().union(*[set(frames[c].index) for c in ok])))
    T, K = len(grid), len(ok)
    R = np.zeros((T, K))
    has = np.zeros((T, K), bool)
    raw = np.full((T, K), np.nan)
    sig = np.full((T, K), np.nan)
    cost = np.full((T, K), np.nan)
    roll = np.zeros((T, K), bool)
    cl = []
    for k, c in enumerate(ok):
        f = frames[c].reindex(grid)
        h = f["close"].notna().to_numpy()
        has[:, k] = h
        r = f["r_cc"].to_numpy(float)
        R[:, k] = np.where(h & np.isfinite(r), r, 0.0)
        raw[:, k] = f["close"].ffill().to_numpy(float)
        rs = pd.Series(np.where(h, r, np.nan), index=grid)
        s = rs.ewm(span=60, min_periods=40, ignore_na=True).std()
        sig[:, k] = s.ffill().to_numpy(float)
        tk, ccy, mult, tick = D.UNIVERSE[c][0], D.UNIVERSE[c][3], D.UNIVERSE[c][4], D.UNIVERSE[c][5]
        fx = _fx(ccy, grid)
        with np.errstate(all="ignore"):
            cost[:, k] = (tick * mult * fx + COMMISSION) / (raw[:, k] * mult * fx)
        rc = f["rollcost"].fillna(False).to_numpy(bool) if D.UNIVERSE[c][2] == "F" else np.zeros(T, bool)
        roll[:, k] = rc
        cl.append(next(kk for kk, v in CLASSES.items() if c in v))
    return Panel(grid, ok, np.array(cl), R, has, raw, sig, cost, roll)


def sub(P: Panel, codes: list) -> Panel:
    """Sub-panel on the union calendar of the given codes (days where none of them trades are dropped)."""
    ix = [P.codes.index(c) for c in codes if c in P.codes]
    keep = P.has[:, ix].any(axis=1)
    return Panel(P.dates[keep], [P.codes[i] for i in ix], P.cls[ix], P.R[keep][:, ix], P.has[keep][:, ix],
                 P.raw[keep][:, ix], P.sig[keep][:, ix], P.cost[keep][:, ix], P.roll[keep][:, ix])


def month_ends(dates: pd.DatetimeIndex, complete_only: bool = True) -> np.ndarray:
    """Indices of the last grid day of each calendar month (the final month dropped if incomplete)."""
    p = dates.to_period("M")
    last = np.flatnonzero(np.r_[p[1:] != p[:-1], True])
    if complete_only and len(last) and dates[-1] < (dates[-1] + pd.offsets.MonthEnd(0)) - pd.Timedelta(days=3):
        last = last[:-1]
    return last


def week_ends(dates: pd.DatetimeIndex) -> np.ndarray:
    w = dates.to_period("W-FRI")
    return np.flatnonzero(np.r_[w[1:] != w[:-1], True])


def hold(S_dec: np.ndarray, dec_idx: np.ndarray, T: int) -> np.ndarray:
    """Expand decision-date signal rows (n_dec x K) to daily rows held until the next decision; 0 before the first."""
    out = np.zeros((T, S_dec.shape[1]))
    for j, t in enumerate(dec_idx):
        e = dec_idx[j + 1] if j + 1 < len(dec_idx) else T
        out[t:e] = S_dec[j]
    return out


def weights_from_signal(P: Panel, S_daily: np.ndarray, dec_idx: np.ndarray | None = None, tgt: float = 0.01) -> np.ndarray:
    """Risk weights. With dec_idx the vol scale is fixed at each decision close and the notional weight held until the
    next decision; without it the scale is recomputed daily."""
    with np.errstate(all="ignore"):
        if dec_idx is None:
            W = S_daily * tgt / P.sig
        else:
            sc = np.where(np.isfinite(P.sig) & (P.sig > 0), tgt / P.sig, np.nan)
            Wd = S_daily[dec_idx] * sc[dec_idx]
            W = hold(np.nan_to_num(Wd), dec_idx, len(P.dates))
    return np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)


def simulate(P: Panel, W: np.ndarray, cost_mult: float = 1.0) -> pd.DataFrame:
    """Daily gross, cost and net of risk weights W (T x K, decided at close t)."""
    Wp = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])        # position held over day t
    gross = (Wp * P.R).sum(axis=1)
    c = np.nan_to_num(P.cost, nan=np.nanmedian(P.cost)) * cost_mult
    trade = (np.abs(W - Wp) * c).sum(axis=1)
    rollc = (2 * np.abs(Wp) * c * P.roll).sum(axis=1)
    cst = trade + rollc
    return pd.DataFrame({"gross": gross, "cost": cst, "net": gross - cst, "gross_lev": np.abs(Wp).sum(axis=1)},
                        index=P.dates)


def rank_weights(v: np.ndarray, mode: str = "rank") -> np.ndarray:
    """Cross-sectional weights on the finite entries of v: 'rank' = demeaned ranks, 'tercile' = top / bottom third equal;
    scaled so sum |w| = 2. Higher v -> long."""
    out = np.zeros_like(v, dtype=float)
    m = np.isfinite(v)
    n = int(m.sum())
    if n < 2:
        return out
    x = v[m]
    if mode == "rank":
        r = pd.Series(x).rank(method="average").to_numpy()
        z = r - r.mean()
    else:
        k = max(1, n // 3)
        o = np.argsort(x, kind="mergesort")
        z = np.zeros(n)
        z[o[-k:]] = 1.0
        z[o[:k]] = -1.0
    s = np.abs(z).sum()
    if s > 0:
        out[m] = 2 * z / s
    return out


def xs_signal(P: Panel, V: np.ndarray, dec_idx: np.ndarray, mode: str = "rank", pooled: bool = False,
              min_n: int = 3) -> np.ndarray:
    """Decision-row signals from a value matrix V (T x K): within class (each class sum|w| = 2) or pooled."""
    S = np.zeros((len(dec_idx), V.shape[1]))
    for j, t in enumerate(dec_idx):
        v = V[t]
        if pooled:
            if np.isfinite(v).sum() >= min_n:
                S[j] = rank_weights(v, mode)
        else:
            for c in np.unique(P.cls):
                ix = np.flatnonzero(P.cls == c)
                vv = v[ix]
                if np.isfinite(vv).sum() >= min_n:
                    S[j, ix] = rank_weights(vv, mode)
    return S


def run_xs(P: Panel, V: np.ndarray, dec_idx: np.ndarray, mode="rank", pooled=False, min_n=3, cost_mult=1.0) -> pd.DataFrame:
    S = xs_signal(P, V, dec_idx, mode, pooled, min_n)
    Sd = hold(S, dec_idx, len(P.dates))
    W = weights_from_signal(P, Sd, dec_idx)
    return simulate(P, W, cost_mult)


def trim(s: pd.Series) -> pd.Series:
    """Drop the leading flat warm-up (before the first non-zero day)."""
    nz = np.flatnonzero(s.to_numpy() != 0)
    return s.iloc[nz[0]:] if len(nz) else s.iloc[:0]
