"""H-AUD-RSF: do the desk's relative-strength flags (|rs_sigma_24h| >= 2.0, |rs_sigma_4h| >= 2.5; desk/xs.py:8, :37-39,
:164) fire at their Gaussian nominal rates (4.55 %, 1.24 %)?

rs_sigma_panel reproduces desk.xs.relative_strength at every hour of a close grid (d0.repro_relative_strength checks the
equality against the live function). Basket = every lake crypto perp with a close (the live basket is the top-60 crypto
perps by turnover; disclosed).
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.readaud import common as C

VOL_WINDOW_H = 168
MIN_SD_OBS = 48
FLAGS = {"24h": (24, 2.0), "4h": (4, 2.5)}
NOMINAL = {k: float(2 * stats.norm.sf(thr)) for k, (_h, thr) in FLAGS.items()}
BAND = (0.77, 1.3)
START = C.utc(2021, 1, 1)


def close_matrix(bars: pl.DataFrame, syms: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Hourly log-close matrix (symbols x hours) on the grid of 1h close_ts; NaN where a bar is missing."""
    ct = bars["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    lo, hi = int(ct.min()), int(ct.max())
    grid = np.arange(lo, hi + 1, C.H1, dtype=np.int64)
    L = np.full((len(syms), len(grid)), np.nan)
    pos = {s: i for i, s in enumerate(syms)}
    si = np.array([pos.get(s, -1) for s in bars["symbol"].to_list()])
    col = ((ct - lo) // C.H1).astype(np.int64)
    ok = si >= 0
    L[si[ok], col[ok]] = np.log(bars["close"].to_numpy()[ok])
    return grid, L


def _rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.c_[np.zeros((x.shape[0], 1)), x], axis=1)
    out = c[:, w:] - c[:, :-w]
    return np.c_[np.full((x.shape[0], w - 1), np.nan), out]


def rs_sigma_panel(L: np.ndarray, horizons=(24, 4)) -> dict[int, np.ndarray]:
    n, T = L.shape
    dr = np.full_like(L, np.nan)
    dr[:, 1:] = L[:, 1:] - L[:, :-1]
    fin = np.isfinite(dr)
    cnt = fin.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        bh = np.where(cnt >= 2, np.nansum(dr, axis=0) / np.maximum(cnt, 1), np.nan)
    rel = dr - bh[None, :]
    rf = np.isfinite(rel)
    x = np.where(rf, rel, 0.0)
    N = _rolling_sum(rf.astype(float), VOL_WINDOW_H)
    S1 = _rolling_sum(x, VOL_WINDOW_H)
    S2 = _rolling_sum(x * x, VOL_WINDOW_H)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (S2 - S1 * S1 / N) / (N - 1)
        sd = np.where(N >= MIN_SD_OBS, np.sqrt(np.maximum(var, 0.0)), np.nan)
    out = {}
    for h in horizons:
        r = np.full_like(L, np.nan)
        r[:, h:] = L[:, h:] - L[:, :-h]
        rfin = np.isfinite(r)
        c = rfin.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = np.where(c >= 2, np.nansum(np.where(rfin, r, 0.0), axis=0) / np.maximum(c, 1), np.nan)
            rs = r - b[None, :]
            out[h] = np.where(np.isfinite(rs) & np.isfinite(sd) & (sd > 0), rs / (sd * math.sqrt(h)), np.nan)
    return out


def _panel():
    types = C.lake_symbol_types()
    bars = C.lake_bars("last", None, START - C.timedelta(days=15))
    syms = sorted(s for s in bars["symbol"].unique().to_list() if not C.is_tradfi(s, types))
    grid, L = close_matrix(bars.filter(pl.col("symbol").is_in(syms)), syms)
    del bars
    return syms, grid, L


def counts() -> dict:
    syms, grid, L = _panel()
    pan = rs_sigma_panel(L)
    keep = grid >= C.ms(START)
    seg = np.where(grid < C.CUT_MS, "IS", "HO")
    out = {"symbols": len(syms), "hours": int(keep.sum())}
    for h, a in pan.items():
        f = np.isfinite(a) & keep[None, :]
        out[f"coin_hours_{h}h"] = {sg: int(f[:, seg == sg].sum()) for sg in ("IS", "HO")}
    out["members_per_hour_median"] = {sg: float(np.median(np.isfinite(L[:, keep & (seg == sg)]).sum(axis=0))) for sg in ("IS", "HO")}
    return out


def study(B: int = 2000) -> dict:
    syms, grid, L = _panel()
    pan = rs_sigma_panel(L)
    keep = grid >= C.ms(START)
    day = C.day_id(grid)
    res = {"symbols": len(syms), "nominal": NOMINAL, "band": BAND}
    for key, (h, thr) in FLAGS.items():
        a = pan[h]
        res[key] = {}
        for sg in ("IS", "HO"):
            cols = keep & ((grid < C.CUT_MS) if sg == "IS" else (grid >= C.CUT_MS))
            sub = a[:, cols]
            fin = np.isfinite(sub)
            hits = (np.abs(np.where(fin, sub, 0.0)) >= thr) & fin
            num = hits.sum(axis=0).astype(float)
            den = fin.sum(axis=0).astype(float)
            g = day[cols]
            rate = float(num.sum() / den.sum())
            draws = C.boot_ratio_of_sums(num, den, g, B=B) / NOMINAL[key]
            ratio = rate / NOMINAL[key]
            if ratio > BAND[1]:
                p = C.p_ge(draws, BAND[1])
            elif ratio < BAND[0]:
                p = C.p_le(draws, BAND[0])
            else:
                p = 1.0
            res[key][sg] = {"coin_hours": int(den.sum()), "days": int(len(np.unique(g))), "rate": rate, "ratio": ratio,
                            "ci90": [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))], "p_outside": p,
                            "side": "above" if ratio > BAND[1] else ("below" if ratio < BAND[0] else "inside"),
                            "empirical_threshold_at_nominal": float(np.quantile(np.abs(sub[fin]), 1 - NOMINAL[key]))}
    C.save("rsf.json", res)
    return res


if __name__ == "__main__":
    print(study() if "study" in sys.argv else counts())
