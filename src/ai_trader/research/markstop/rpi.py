"""MEC-RPI-TRIG: among tape stop triggers (mstape, DATAOPS), is the first through-print more often an RPI print when the
mark does not cross?

Events: data/research/mstape/events/<SYM>.parquet on the markk coins, found = True (a print at or through the level exists).
Trigger minute m = floor(t_trig_us / 60 s) (mark-minute index from MARK0); decision time ms_i = DAY0 + 3 s x i (mstape's grid);
decision minute md. Mark 'crosses in x': long (side +1) mark low[x] <= level, short high[x] >= level.
ctype: mark_first if the mark crosses in any minute md + 1 .. m - 1; else both if it crosses in m; else next_minute if in
m + 1; else last_only. RPI = trig_rpi != 0. Statistic: ratio = share RPI (last_only) / share RPI (both).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.markstop import common as C

THR = 2.0
COLS = ["symbol", "i", "side", "level", "tier", "ms_j", "found", "t_trig_us", "trig_rpi", "day"]


def events() -> pl.DataFrame:
    mk = set(C.coins())
    fs = [p for p in sorted((C.MSTAPE / "events").glob("*.parquet")) if p.stem in mk]
    return pl.concat([pl.read_parquet(p, columns=COLS) for p in fs]).sort("symbol", "ms_j")


def classify(ev: pl.DataFrame) -> pl.DataFrame:
    out = []
    for (sym,), g in ev.filter(pl.col("found")).group_by(["symbol"]):
        mk = C.mark_arrays(sym)
        lo, hi = mk["low"], mk["high"]
        side = g["side"].to_numpy().astype(int)
        lev = g["level"].to_numpy().astype(float)
        m = ((g["t_trig_us"].to_numpy() // 1000 - C.ms(C.MARK0)) // C.MIN).astype(np.int64)
        md = ((C.ms(C.DAY0) + g["i"].to_numpy().astype(np.int64) * C.S3 - C.ms(C.MARK0)) // C.MIN).astype(np.int64)

        def cross(x):
            x = np.clip(x, 0, C.NM - 1)
            return np.where(side > 0, lo[x] <= lev, hi[x] >= lev)
        earlier = np.zeros(len(m), bool)
        span = np.maximum(m - md - 1, 0)
        for d in range(1, int(span.max()) + 1 if len(span) else 1):
            use = span >= d
            if not use.any():
                break
            earlier |= use & cross(md + d)
        c_m, c_n = cross(m), cross(m + 1)
        ct = np.where(earlier, "mark_first", np.where(c_m, "both", np.where(c_n, "next_minute", "last_only")))
        out.append(g.with_columns(pl.Series("ctype", ct), pl.Series("mark_ok", np.isfinite(lo[np.clip(m, 0, C.NM - 1)]) & (m + 1 < C.NM)),
                                  (pl.col("trig_rpi") != 0).alias("rpi")))
    return pl.concat(out)


def ratio_test(lo_rpi: np.ndarray, lo_day: np.ndarray, b_rpi: np.ndarray, b_day: np.ndarray, thr: float = THR,
               B: int = C.B_BOOT, seed: int = C.SEED) -> dict:
    """Ratio of RPI shares (last_only / both) vs thr (H1 > thr): day-cluster bootstrap (a draw with no RPI both-event gives
    +inf, on the H1 side; 0 / 0 gives NaN and is dropped) and the delta-method CR1 z on the log ratio (analytic)."""
    days = np.unique(np.r_[lo_day, b_day])
    G = len(days)
    il, ib = np.searchsorted(days, lo_day), np.searchsorted(days, b_day)
    nl = np.bincount(il, minlength=G).astype(float)
    rl = np.bincount(il, weights=lo_rpi.astype(float), minlength=G)
    nb = np.bincount(ib, minlength=G).astype(float)
    rb = np.bincount(ib, weights=b_rpi.astype(float), minlength=G)
    base = {"n_last_only": int(nl.sum()), "n_both": int(nb.sum()), "rpi_last_only": int(rl.sum()), "rpi_both": int(rb.sum()), "days": G}
    if nl.sum() < 30 or nb.sum() < 30:
        return {**base, "data_short": True}
    p1, p2 = rl.sum() / nl.sum(), rb.sum() / nb.sum()
    ratio = p1 / p2 if p2 > 0 else (math.inf if p1 > 0 else float("nan"))
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in range(B):
            w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
            a1, a2 = (w @ rl) / max(w @ nl, 1e-12), (w @ rb) / max(w @ nb, 1e-12)
            d[b] = a1 / a2 if a2 > 0 else (math.inf if a1 > 0 else np.nan)
    out = {**base, "share_last_only": p1, "share_both": p2, "ratio": ratio, "thr": thr,
           "lo5": float(np.nanquantile(d, 0.05)), "hi95": float(np.nanquantile(d, 0.95)), "p_reg": C.p_gt(d, thr), "p_opp": C.p_lt(d, thr)}
    if p1 > 0 and p2 > 0 and G > 1:
        e = (rl - p1 * nl) / (p1 * nl.sum()) - (rb - p2 * nb) / (p2 * nb.sum())
        se = math.sqrt(G / (G - 1) * float((e * e).sum()))
        z = (math.log(ratio) - math.log(thr)) / se if se > 0 else float("nan")
        out.update({"se_log_ratio": se, "z": z, "p_analytic": C.norm_sf(z) if np.isfinite(z) else None,
                    "p_analytic_opp": C.norm_sf(-z) if np.isfinite(z) else None})
    else:
        out.update({"p_analytic": None, "p_analytic_opp": None})
    return out
