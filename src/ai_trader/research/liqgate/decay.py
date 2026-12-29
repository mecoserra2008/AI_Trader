"""H-AUD-D3LIQ-DECAY: in bins where the D3 gate's liquidation term carries most of its excess, are realised 5m jumps
fewer than the gate projects (C_liq = sum y / sum lambda < 1)?

Replay = GATEAUD's (gateaud.d3.panel on the gate's own 1m cache, lake liquidations with prints known > 60 s after their
minute dropped, live formulas). Per pool symbol and 5m bin (bin open minute m):
  L(m)    gates.liq_kernel over the replay's cluster minutes (cluster minutes before m); liq = gamma L / base_1m
  self    the gate's self / mu; release = ratio - self - liq (1 outside release bins; release bins are excluded)
  lag     m - (last cluster minute before m)
  sample  ok bins (GATEAUD's ok), covered (COVERAGE RULE at m), not a release bin, ratio > 1, liq / (ratio - 1) >= 0.5,
          lag in a bucket (0, 15], (15, 60], (60, 180]; the verdict uses (0, 60].
  C_liq   sum y / sum (mu x ratio).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import data as D


def panel(outcome: bool = True) -> pl.DataFrame:
    from ai_trader.research.gateaud import d3

    m1 = d3.read_cache(hi_ms=C.AS_OF)
    lo = int(m1["minute"].min()) * C.MIN
    liq, _ = d3.read_liq(lo - 31 * C.H1, C.AS_OF, G.POOL)
    p, rp = d3.panel(m1, liq, d3.releases_ms(), G.POOL, with_minutes=True)
    hours = D.covered_hours()
    rows = []
    for sym in G.POOL:
        r = rp.filter(pl.col("symbol") == sym).sort("minute")
        if r.height == 0:
            continue
        mins = r["minute"].to_numpy().astype(np.int64)
        fl = r["liq_cluster"].to_numpy().astype(float)
        L = G.liq_kernel(fl)
        last = np.maximum.accumulate(np.where(fl > 0, mins, -10 ** 12))
        last_before = np.concatenate([[-10 ** 12], last[:-1]])       # cluster minutes strictly before m
        present = set(m1.filter(pl.col("symbol") == sym)["minute"].to_list())
        cov = np.array([m in present for m in mins]) & D.covered_mask(mins, hours)
        rows.append(pl.DataFrame({"symbol": [sym] * len(mins), "minute": mins, "liq": G.LIQ_GAMMA * L / G.LIQ_BASE_1M,
                                  "lag": mins - last_before, "covered": cov}))
    mt = pl.concat(rows)
    q = p.join(mt, on=["symbol", "minute"], how="left").with_columns(
        (pl.col("ratio") - pl.col("self_rel") - pl.col("liq")).alias("release"))
    if not outcome:
        q = q.drop("y")
    return q


def sample(q: pl.DataFrame, lo: int, hi: int, bucket: tuple[int, int]) -> pl.DataFrame:
    a, b = bucket
    return q.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok") & pl.col("covered").fill_null(False)
                    & (pl.col("release") < 1.0 + 1e-6) & (pl.col("ratio") > 1.0)
                    & (pl.col("liq") >= C.DECAY_SHARE * (pl.col("ratio") - 1.0))
                    & (pl.col("lag") > a) & (pl.col("lag") <= b))


def c_stats(s: pl.DataFrame) -> dict:
    if s.height == 0 or s["lam"].sum() <= 0:
        return {"c": None, "pass": False, "fail": False, "p": 1.0, "bins": 0}
    d = s.group_by("day").agg(pl.col("y").sum().alias("a"), pl.col("lam").sum().alias("b"),
                              (pl.col("mu") * (pl.col("release") + pl.col("self_rel"))).sum().alias("m0"),
                              (pl.col("mu") * pl.col("liq")).sum().alias("ml"), pl.col("mu").sum().alias("mu")).sort("day")
    a, b = d["a"].to_numpy().astype(float), d["b"].to_numpy().astype(float)
    c = float(a.sum() / b.sum())
    dr = C.boot_ratio_days(a, b)
    lb, ub = C.q05_q95(dr)
    an = C.delta_ratio(a, b, 1.0)
    k = (a.sum() - d["m0"].sum()) / d["ml"].sum() if d["ml"].sum() > 0 else None
    return {"c": c, "lb95": lb, "ub95": ub, "p": C.p_ge(dr, 1.0), "analytic": an, "bins": int(s.height), "days": int(len(d)),
            "jumps": float(a.sum()), "sum_lam": float(b.sum()), "sum_mu": float(d["mu"].sum()), "ratio_vs_mu": float(a.sum() / d["mu"].sum()),
            "mean_ratio_pred": float(s["ratio"].mean()), "implied_liq_scale": k, "implied_gamma": (k * G.LIQ_GAMMA) if k is not None else None,
            "elevated_share": float(s["elevated"].mean()), "pass": bool(ub is not None and ub < 1.0), "fail": bool(lb is not None and lb > 1.0)}
