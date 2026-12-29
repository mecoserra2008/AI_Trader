"""H-REP-RSF-BN: replication of H-AUD-RSF on Binance 1h bars (data/research/casclong/bn1h).

|rs_sigma_4h| >= 2.5 (desk/xs.py FLAG_RULES) should fire at the Gaussian nominal 1.24 %; on Bybit it fired at 2.1x. Here:
the share of Binance coin-hours with |rs_sigma_4h| >= 2.5 (rs against the equal-weight basket of every Binance perp with a
close; readaud.rsf.rs_sigma_panel, frozen) over the nominal, and the empirical |rs_sigma_4h| quantile at the nominal rate.
bn1h hours that hold a filler minute (REPL-2's rule on the symbol's 1m klines) are dropped before anything else.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.repl2b import common as C

THR_4H = 2.5
RATIO_BAR = 1.3
Q_BAND = (2.8, 3.4)
H_BINS = np.round(np.arange(2.0, 6.0 + 1e-9, 0.001), 3)          # histogram edges for the quantile bootstrap
N_BOOT = 2000


def nominal() -> float:
    from ai_trader.research.readaud import rsf as R

    return R.NOMINAL["4h"]


def symbols() -> list[str]:
    return sorted(p.stem for p in C.BN1H.glob("*.parquet"))


GRID_LO = C.ms(2021, 1, 1, 1)                # first 1h close on disk (bn1h starts 2021-01-01 00:00 opens)
GRID_HI = C.ms(2026, 12, 20)                 # last close (the 2026-12-19 23:00 bar)
BLOCK_H, WARM_H = 8760, 240


def load_closes(infos: dict[str, dict]) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    """Log-close matrix (symbols x hours) on the grid of 1h close times (ts + 1 h); filler hours dropped (NaN). Filled one
    symbol at a time (memory)."""
    syms = symbols()
    grid = np.arange(GRID_LO, GRID_HI + 1, C.H1, dtype=np.int64)
    L = np.full((len(syms), len(grid)), np.nan)
    cnt = {"rows": 0, "dropped_hours": 0, "symbols": len(syms), "without_klines": [], "outside_grid": 0}
    for k, s in enumerate(syms):
        d = pl.read_parquet(C.BN1H / f"{s}.parquet", columns=["ts", "close"]).sort("ts")
        cnt["rows"] += d.height
        info = infos.get(s)
        if info is None or not info.get("rows"):
            cnt["without_klines"].append(s)
        else:
            bad = C.drop_mask_hours(d["ts"].to_numpy(), info)
            cnt["dropped_hours"] += int(bad.sum())
            d = d.filter(~pl.Series(bad))
        col = (d["ts"].to_numpy().astype(np.int64) + C.H1 - GRID_LO) // C.H1
        cl = d["close"].to_numpy()
        ok = (col >= 0) & (col < len(grid)) & (cl > 0)
        cnt["outside_grid"] += int(((col < 0) | (col >= len(grid))).sum())
        L[k, col[ok]] = np.log(cl[ok])
    return syms, grid, L, cnt


def rs4_blocked(L: np.ndarray, block: int = BLOCK_H, warm: int = WARM_H) -> np.ndarray:
    """readaud.rsf.rs_sigma_panel(L, (4,)) computed on time blocks with a 240-hour warm-up (the statistic at an hour uses the
    previous 168 hourly relative returns and the 4-hour return only), to bound memory. Equal to the unblocked panel up to
    the cumulative-sum rounding (checked in the premise)."""
    from ai_trader.research.readaud import rsf as R

    n, T = L.shape
    out = np.full((n, T), np.nan)
    for a in range(0, T, block):
        lo = max(0, a - warm)
        hi = min(T, a + block)
        sub = R.rs_sigma_panel(L[:, lo:hi], horizons=(4,))[4]
        out[:, a:hi] = sub[:, a - lo:]
    return out


def panel(infos: dict[str, dict]):
    syms, grid, L, cnt = load_closes(infos)
    a = rs4_blocked(L)
    del L
    return syms, grid, a, cnt


def seg_cols(grid: np.ndarray, seg: str) -> np.ndarray:
    lo, hi = C.RSF_IS if seg == "IS" else C.RSF_HO
    return (grid >= lo) & (grid < hi)


def counts(infos: dict[str, dict]) -> dict:
    syms, grid, a, cnt = panel(infos)
    out = {"load": cnt}
    for sg in ("IS", "HO"):
        cols = seg_cols(grid, sg)
        fin = np.isfinite(a[:, cols])
        out[sg] = {"coin_hours": int(fin.sum()), "hours": int(cols.sum()), "days": int(len(np.unique(grid[cols] // C.DAY))),
                   "symbols": int((fin.sum(axis=1) > 0).sum()), "median_members": float(np.median(fin.sum(axis=0)))}
    return out


def ratio_se(num: np.ndarray, den: np.ndarray, g: np.ndarray) -> float:
    """Day-cluster (delta-method) SE of sum(num) / sum(den)."""
    ug, inv = np.unique(g, return_inverse=True)
    sn = np.bincount(inv, weights=num)
    sd = np.bincount(inv, weights=den)
    R = sn.sum() / sd.sum()
    e = sn - R * sd
    G = len(ug)
    return float(math.sqrt(G / (G - 1) * np.sum(e * e)) / sd.sum())


def quantile_boot(absrs: np.ndarray, day: np.ndarray, q: float, B: int = N_BOOT, seed: int = C.SEED) -> np.ndarray:
    """Day-cluster bootstrap of the upper-q quantile of |rs| from per-day histograms (bins 0.001 on [2, 6], plus below /
    above). Returns B draws (bin upper edges; resolution 0.001)."""
    ud, inv = np.unique(day, return_inverse=True)
    nb = len(H_BINS) + 1
    idx = np.searchsorted(H_BINS, absrs, side="right")          # 0 = below 2.0, nb-1... = above 6
    Hm = np.zeros((len(ud), nb + 1))
    np.add.at(Hm, (inv, idx), 1.0)
    n_day = Hm.sum(axis=1)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    edges_up = np.r_[H_BINS, np.inf]                             # bin k (k >= 1) covers [H_BINS[k-1], H_BINS[k])
    for b in range(B):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud)).astype(float)
        cnts = w @ Hm
        N = w @ n_day
        tail = np.cumsum(cnts[::-1])[::-1]                        # tail[k] = count in bins >= k
        k = np.flatnonzero(tail >= q * N)
        kk = int(k[-1]) if len(k) else 0
        out[b] = H_BINS[kk - 1] if kk >= 1 else 0.0
        _ = edges_up
    return out


def study(infos: dict[str, dict], B: int = N_BOOT) -> dict:
    from ai_trader.research.readaud import common as RC

    syms, grid, a, cnt = panel(infos)
    nom = nominal()
    day = grid // C.DAY
    res = {"load": cnt, "nominal": nom, "symbols": len(syms)}
    for sg in ("IS", "HO"):
        cols = seg_cols(grid, sg)
        sub = a[:, cols]
        fin = np.isfinite(sub)
        hits = (np.abs(np.where(fin, sub, 0.0)) >= THR_4H) & fin
        num = hits.sum(axis=0).astype(float)
        den = fin.sum(axis=0).astype(float)
        g = day[cols]
        keep = den > 0
        num, den, g = num[keep], den[keep], g[keep]
        rate = float(num.sum() / den.sum())
        draws = RC.boot_ratio_of_sums(num, den, g, B=B) / nom
        ratio = rate / nom
        se = ratio_se(num, den, g) / nom
        absrs = np.abs(sub[fin])
        dd = np.broadcast_to(day[cols][None, :], sub.shape)[fin]
        qpt = float(np.quantile(absrs, 1 - nom))
        qd = quantile_boot(absrs, dd, nom, B=B)
        res[sg] = {"coin_hours": int(den.sum()), "days": int(len(np.unique(g))), "rate": rate, "ratio": ratio,
                   "lb95": float(np.quantile(draws, 0.05)), "ub95": float(np.quantile(draws, 0.95)),
                   "p_reg": C.p_ge_boot(draws, RATIO_BAR), "p_opp": C.p_le_boot(draws, RATIO_BAR),
                   "se_analytic": se, "z_analytic": (ratio - RATIO_BAR) / se if se > 0 else None,
                   "p_analytic": C.norm_sf((ratio - RATIO_BAR) / se) if se > 0 else None,
                   "q_point": qpt, "q_ci90": [float(np.quantile(qd, 0.05)), float(np.quantile(qd, 0.95))],
                   "q_inside_band": bool(np.quantile(qd, 0.05) >= Q_BAND[0] and np.quantile(qd, 0.95) <= Q_BAND[1]),
                   "q_outside_band": bool(np.quantile(qd, 0.95) < Q_BAND[0] or np.quantile(qd, 0.05) > Q_BAND[1])}
    C.save("res_rsf_bn.json", res)
    return res
