"""H-MEC-LQ-LAG: do liquidation prints arrive late during the coin's own cascades?

Per print (covered event minute for its symbol): lag = known_ts - event_ts in seconds (collector.rs: known_ts =
max(received, T), so lags are >= 0). Cluster prints = prints in the symbol's own R-FLOW-2 cluster minutes; other = the
rest. Lags are put on a 50 ms grid up to 600 s (one overflow cell); each p90 is floored at 0.05 s (one grid step) before
the ratio, so a zero p90 cannot make it infinite. Ratio = p90(cluster) / p90(other), print-weighted, per part.
Test: UTC-day cluster bootstrap of the ratio (2,000 draws; histograms per day); analytic companion: the share of
cluster prints above p90(other), H0 share <= 0.10, delta method with the UTC-day sandwich.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C
from . import data as D

STEP_S = 0.05
MAX_S = 600.0
NB = int(MAX_S / STEP_S) + 1


def prints_table() -> pl.DataFrame:
    """Covered prints with lag_s, is_cluster, day, part."""
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    cl = D.clusters().select("symbol", "minute").with_columns(pl.lit(True).alias("is_cluster"))
    out = []
    for s in sorted(liq["symbol"].unique().to_list()):
        fm = D.flow_minutes(s)["minute"].to_numpy().astype(np.int64)
        if len(fm) == 0:
            continue
        cm = fm[D.covered_mask(fm, hours)]
        q = liq.filter(pl.col("symbol") == s).with_columns((pl.col("ts") // C.MIN).alias("minute"))
        q = q.filter(pl.col("minute").is_in(cm.tolist()))
        out.append(q.select("symbol", "minute", "ts", "k"))
    t = pl.concat(out).join(cl, on=["symbol", "minute"], how="left").with_columns(pl.col("is_cluster").fill_null(False))
    return t.with_columns(((pl.col("k") - pl.col("ts")) / 1000.0).alias("lag_s"), (pl.col("ts") // C.DAY).alias("day"))


def _hist(lags: np.ndarray) -> np.ndarray:
    i = np.minimum(np.floor(np.maximum(lags, 0.0) / STEP_S + 1e-9).astype(np.int64), NB - 1)
    return np.bincount(i, minlength=NB).astype(float)


def _p90(h: np.ndarray) -> float:
    n = h.sum()
    if n <= 0:
        return float("nan")
    c = np.cumsum(h)
    k = int(np.searchsorted(c, 0.9 * n))
    return max((k + 1) * STEP_S, STEP_S)       # upper edge of the cell holding the 90th percentile, floored at one step


def lag_stats(t: pl.DataFrame, lo: int, hi: int, B: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    q = t.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
    days = sorted(q["day"].unique().to_list())
    if not days or q.filter(pl.col("is_cluster")).height == 0:
        return {"ratio": None, "pass": False, "fail": False, "p": 1.0}
    Hc = np.zeros((len(days), NB))
    Ho = np.zeros((len(days), NB))
    for i, d in enumerate(days):
        g = q.filter(pl.col("day") == d)
        Hc[i] = _hist(g.filter(pl.col("is_cluster"))["lag_s"].to_numpy())
        Ho[i] = _hist(g.filter(~pl.col("is_cluster"))["lag_s"].to_numpy())
    pc, po = _p90(Hc.sum(0)), _p90(Ho.sum(0))
    ratio = pc / po
    rng = np.random.default_rng(seed)
    dr = np.empty(B)
    G = len(days)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        dr[b] = _p90(w @ Hc) / _p90(w @ Ho)
    lb, ub = C.q05_q95(dr)
    # analytic companion: share of cluster prints with lag above p90(other); H0 share <= 0.10
    thr_cell = int(round(po / STEP_S))
    above = Hc[:, thr_cell:].sum(1)
    n = Hc.sum(1)
    s = above.sum() / n.sum()
    e = above - s * n
    se = math.sqrt(G / max(G - 1, 1) * float(np.sum(e * e))) / n.sum() if G > 1 else float("nan")
    z = (s - 0.10) / se if se and se > 0 else float("nan")
    return {"p90_cluster_s": pc, "p90_other_s": po, "ratio": ratio, "lb95": lb, "ub95": ub, "p": C.p_le(dr, 1.0),
            "share_above_p90_other": s, "analytic": {"se": se, "z": z, "p_gt": C.norm_sf(z) if np.isfinite(z) else None},
            "median_cluster_s": float(np.median(q.filter(pl.col("is_cluster"))["lag_s"].to_numpy())),
            "median_other_s": float(np.median(q.filter(~pl.col("is_cluster"))["lag_s"].to_numpy())),
            "prints_cluster": int(n.sum()), "prints_other": int(Ho.sum()), "days": G,
            "late_60s_cluster": int(Hc[:, int(60 / STEP_S):].sum()), "late_60s_other": int(Ho[:, int(60 / STEP_S):].sum()),
            "pass": bool(lb is not None and lb > 1.0 and ratio >= C.LAG_RATIO and pc >= C.LAG_MIN_S),
            "fail": bool(ub is not None and ub < C.LAG_RATIO)}
