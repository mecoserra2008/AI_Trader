"""MRA-REG-2: v0 labels from 1h bars (live: agent/session.py:274, label(market_frame(sym, '1h', t), 1.0)) vs from 4h bars
(label(f4, bar_hours=4.0): ml/features.py:110, research/forward_tests.py:420, bos_regimes_study.py:138, kalman_fv_study.py:109,
intraday_geometry.py:170). research.regimes.label is imported read-only (pinned by DESKCAL).

At each common 4h close (a 1h close_ts equal to a 4h close_ts) with both dir_states non-null: disagreement = 1{dir_1h != dir_4h}.
Share pooled over symbols and closes; two-way bootstrap (day moving blocks of 5 x symbols); analytic companion: delta-method
two-way SE (NW over days, lag 5).
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl

from ai_trader.research.modelrisk import common as C
from ai_trader.research.modelrisk import sig as S

BAR = 0.20
LB = 0.15


def labels(sym: str, as_of: datetime = C.READ_AS_OF) -> pl.DataFrame:
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    f1 = label(market_frame(sym, "1h", as_of, funding=False, oi=False), 1.0).select("close_ts", pl.col("dir_state").alias("d1"), pl.col("vol_state").alias("v1"))
    f4 = label(market_frame(sym, "4h", as_of, funding=False, oi=False).sort("event_ts"), bar_hours=4.0).select(
        "close_ts", pl.col("dir_state").alias("d4"), pl.col("vol_state").alias("v4"))
    j = f1.join(f4, on="close_ts", how="inner").filter(pl.col("close_ts") < as_of)
    return j.with_columns(pl.lit(sym).alias("symbol"), pl.col("close_ts").alias("t"))


def panel(symbols=None) -> pl.DataFrame:
    out = []
    for sym in symbols or C.UNIVERSE_L:
        j = labels(sym)
        out.append(j.with_columns(
            pl.when(pl.col("d1").is_not_null() & pl.col("d4").is_not_null()).then((pl.col("d1") != pl.col("d4")).cast(pl.Float64)).otherwise(None).alias("dis_dir"),
            pl.when(pl.col("v1").is_not_null() & pl.col("v4").is_not_null()).then((pl.col("v1") != pl.col("v4")).cast(pl.Float64)).otherwise(None).alias("dis_vol"),
        ).select("symbol", "t", "d1", "d4", "v1", "v4", "dis_dir", "dis_vol"))
        C.log(f"{sym}: {out[-1].height}")
    return pl.concat(out)


def segment(df: pl.DataFrame, seg: str) -> pl.DataFrame:
    if seg == "IS":
        return df.filter((pl.col("t") >= C.REG_IS_START) & (pl.col("t") < C.CUT))
    return df.filter(pl.col("t") >= C.CUT)


def share_stat(df: pl.DataFrame, col: str = "dis_dir") -> dict:
    Sm, N, days, syms = S.cells(df, col)
    share = Sm.sum() / N.sum()
    rng = np.random.default_rng(C.SEED + 13)
    nd, ns = Sm.shape
    draws = np.empty(C.B_BOOT)
    for b in range(C.B_BOOT):
        wd, ws = C.block_weights(nd, S.BLOCK_DAYS, rng), C.sym_weights(ns, rng)
        draws[b] = float(wd @ Sm @ ws / (wd @ N @ ws))
    z = Sm - share * N
    zd = z.sum(axis=1)
    v_day = C.nw_var_mean(zd, S.NW_LAG_DAYS) * nd * nd
    zs = z.sum(axis=0)
    v_sym = ns / (ns - 1) * float(zs @ zs)
    v = v_day + v_sym - float((z * z).sum())
    if v <= 0:
        v = max(v_day, v_sym)
    se = math.sqrt(v) / N.sum()
    p = C.p_ge_boot(draws, LB)                       # H0 share <= 0.15
    p_an = C.norm_sf((share - LB) / se) if se > 0 else 1.0
    lo95 = float(np.quantile(draws, 0.05))           # one-sided 95 % lower bound
    hi95 = float(np.quantile(draws, 0.95))
    by_state = {}
    return {"share": float(share), "lb95": lo95, "ub95": hi95, "se_analytic": se, "p": p, "p_analytic": p_an, "n": int(N.sum()), "days": nd,
            "symbols": ns, "pass": bool(share >= BAR and lo95 > LB), "fail": bool(hi95 < BAR), "by_state": by_state}


def crosstab(df: pl.DataFrame, a: str = "d1", b: str = "d4") -> list[dict]:
    d = df.filter(pl.col(a).is_not_null() & pl.col(b).is_not_null()).group_by([a, b]).len().sort([a, b])
    return d.to_dicts()
