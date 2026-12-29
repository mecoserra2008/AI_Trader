"""REP-REG2-X: 1h vs 4h v0 direction-label disagreement (source MRA-REG-2, modelrisk.reg) on new universes, plus the R9
transfer share (descriptive).

Labels: regimes.label(frame_1h, 1.0) and regimes.label(frame_4h, 4.0) on the same symbol (pinned, imported read-only),
compared at common 4h closes (a 1h close_ts equal to a 4h close_ts) with both dir_states non-null:
  dis_dir = 1{dir_1h != dir_4h}; share pooled over symbols and closes; two-way bootstrap (day moving blocks of 5 x symbols)
  and the delta-method companion, both from modelrisk.reg.share_stat (imported unchanged).
R9 transfer: P(cell_4h = R9 | cell_1h = R9) and P(cell_1h = R9 | cell_4h = R9) at the same closes (descriptive, CI from the
same bootstrap).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.sigrep import common as C


def pair_labels(f1: pl.DataFrame, f4: pl.DataFrame, sym: str) -> pl.DataFrame:
    from ai_trader.research.regimes import label

    if f1.height < 200 or f4.height < 200:
        return pl.DataFrame()
    a = label(f1, 1.0).select(pl.col("close_ts").dt.cast_time_unit("us"), pl.col("dir_state").alias("d1"), pl.col("cell").alias("c1"))
    b = label(f4.sort("event_ts"), 4.0).select(pl.col("close_ts").dt.cast_time_unit("us"), pl.col("dir_state").alias("d4"), pl.col("cell").alias("c4"))
    j = a.join(b, on="close_ts", how="inner")
    return j.with_columns(
        pl.lit(sym).alias("symbol"), pl.col("close_ts").alias("t"),
        pl.when(pl.col("d1").is_not_null() & pl.col("d4").is_not_null()).then((pl.col("d1") != pl.col("d4")).cast(pl.Float64)).otherwise(None).alias("dis_dir"),
        pl.when(pl.col("c1").is_not_null() & pl.col("c4").is_not_null() & (pl.col("c1") == "R9")).then((pl.col("c4") == "R9").cast(pl.Float64)).otherwise(None).alias("r9_4_given_1"),
        pl.when(pl.col("c1").is_not_null() & pl.col("c4").is_not_null() & (pl.col("c4") == "R9")).then((pl.col("c1") == "R9").cast(pl.Float64)).otherwise(None).alias("r9_1_given_4"),
    ).select("symbol", "t", "d1", "d4", "c1", "c4", "dis_dir", "r9_4_given_1", "r9_1_given_4")


def segment(df: pl.DataFrame, seg: str, is_start_ms: int, end_ms: int | None = None) -> pl.DataFrame:
    t = pl.col("t").dt.epoch("ms")
    if seg == "IS":
        return df.filter((t >= is_start_ms) & (t < C.CUT))
    d = df.filter(t >= C.CUT)
    return d.filter(t < end_ms) if end_ms else d


def share(df: pl.DataFrame, col: str = "dis_dir") -> dict:
    from ai_trader.research.modelrisk import reg as MR

    d = df.filter(pl.col(col).is_not_null())
    if d.height == 0 or d["symbol"].n_unique() < 2:
        return {"n": d.height, "empty": True}
    return MR.share_stat(d, col)


def prop_ci(df: pl.DataFrame, col: str) -> dict:
    """Share of `col` (0/1, nulls skipped) with the two-way bootstrap 95 % CI (descriptive)."""
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as MS

    d = df.filter(pl.col(col).is_not_null())
    if d.height == 0:
        return {"n": 0}
    Sm, N, days, syms = MS.cells(d, col)
    rng = np.random.default_rng(C.SEED + 29)
    nd, ns = Sm.shape
    draws = np.empty(C.N_BOOT)
    for b in range(C.N_BOOT):
        wd = MC.block_weights(nd, 5, rng)
        ws = MC.sym_weights(ns, rng) if ns >= 2 else np.ones(ns)
        den = wd @ N @ ws
        draws[b] = float(wd @ Sm @ ws / den) if den > 0 else np.nan
    return {"share": float(Sm.sum() / N.sum()), "ci95": [float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))],
            "n": int(N.sum()), "days": nd, "symbols": ns}


def crosstab(df: pl.DataFrame) -> list[dict]:
    d = df.filter(pl.col("d1").is_not_null() & pl.col("d4").is_not_null()).group_by(["d1", "d4"]).len().sort(["d1", "d4"])
    return d.to_dicts()
