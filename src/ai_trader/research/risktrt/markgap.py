"""H-TRT-MARKGAP: is a coin's mark-vs-last trigger disagreement share a persistent trait?

Units are READAUD's MEC-MARK units (repl2b.wick.build = readaud.mark.units on lake 1h last and mark bars, checked equal in
D-REPL2B-0): entry at every 1h close, stops at 1.5 / 2.5 / 4 sigma_1h, both sides, 72-hour path; a unit counts when either
price crosses. Disagreement = the first crossing hour differs between last and mark (fl != fm). Per crypto coin and part: the
share of disagreeing units. Part A = entries in [2026-10-08, 2026-12-01), Part B = [2026-12-01, the last complete entry).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.risktrt import common as C

PART_A = (C.ms(2026, 10, 8), C.ms(2026, 12, 1))
PART_B0 = C.ms(2026, 12, 1)
MIN_UNITS = 100
RHO_MIN, RHO_LB = 0.5, 0.3


def units() -> pl.DataFrame:
    from ai_trader.research.repl2b import wick as W

    p = C.OUT / "markgap_units.parquet"
    if p.is_file():
        return pl.read_parquet(p)
    df = W.build().select("symbol", "t", "k", "side", "fl", "fm", "cls", "dis")
    df.write_parquet(C.out("markgap_units.parquet"))
    return df


def per_coin(df: pl.DataFrame) -> pl.DataFrame:
    x = df.with_columns(pl.when((pl.col("t") >= PART_A[0]) & (pl.col("t") < PART_A[1])).then(pl.lit("A"))
                          .when(pl.col("t") >= PART_B0).then(pl.lit("B")).otherwise(pl.lit("")).alias("part"))
    g = x.filter(pl.col("part") != "").group_by("cls", "symbol", "part").agg(pl.len().alias("n"), pl.col("dis").mean().alias("share"))
    a = g.filter(pl.col("part") == "A").drop("part")
    b = g.filter(pl.col("part") == "B").drop("part")
    return a.join(b, on=["cls", "symbol"], suffix="_B")


def counts(df: pl.DataFrame) -> dict:
    j = per_coin(df)
    out = {}
    for cls in ("crypto", "tradfi"):
        y = j.filter(pl.col("cls") == cls)
        out[cls] = {"coins_both_parts": y.height, "eligible": int(((y["n"] >= MIN_UNITS) & (y["n_B"] >= MIN_UNITS)).sum()),
                    "units_A_median": float(y["n"].median()) if y.height else None, "units_B_median": float(y["n_B"].median()) if y.height else None}
    out["t_max"] = C.iso(int(df["t"].max()))
    return out


def study(df: pl.DataFrame | None = None) -> dict:
    from ai_trader.research.costaud import common as CC

    df = df if df is not None else units()
    j = per_coin(df)
    res = {}
    for cls in ("crypto", "tradfi"):
        y = j.filter((pl.col("cls") == cls) & (pl.col("n") >= MIN_UNITS) & (pl.col("n_B") >= MIN_UNITS))
        r = CC.spearman_boot(y["share"].to_numpy(), y["share_B"].to_numpy())
        if r.get("rho") is None:
            res[cls] = {"coins": y.height}
            continue
        r["p_analytic"] = C.fisher_z_p(r["rho"], r["n"], RHO_LB)
        r["coins"] = y.height
        r["share_A_median"] = float(y["share"].median())
        r["share_B_median"] = float(y["share_B"].median())
        r["top5_B"] = y.sort("share_B", descending=True).head(5).select("symbol", "share", "share_B").to_dicts()
        r["pass"] = bool(r["rho"] >= RHO_MIN and r["p10"] > RHO_LB)
        r["fail"] = bool(r["p95"] < RHO_MIN)
        res[cls] = r
    C.save("res_markgap.json", res)
    return res
