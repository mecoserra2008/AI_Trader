"""COSTTRT pass 1: compact per-observation tables from COSTAUD's per-decision files (no flow_3s, no lake).

    taker.parquet  crypto taker decisions with a tier: symbol, tier, unit (symbol|tier), t, slip
    tf.parquet     TradFi taker decisions: symbol, t, slip, session
    peg.parquet    crypto 15-min-grid peg decisions with a tier and both sides costed: unit, tier, t, cost (side mean)
    peg4h.parquet  crypto 4 h-close peg decisions with both sides costed: symbol, tier at the close (-1 none), t, cost
    stop.parquet / stop_mid.parquet  crypto stop triggers of tiered decisions: unit, tier, t (trigger time), slip

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costtrt.build
"""

from __future__ import annotations

import gc
import json
import sys

import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costaud.premise import session_of
from ai_trader.research.costtrt import common as C

TAKER_COLS = ["symbol", "t", "i", "tier", "cls", "stype", "slip"]


def _unit(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns((pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit"))


def taker_all() -> pl.DataFrame:
    return C.load_kind("taker", TAKER_COLS)


def build() -> dict:
    T = taker_all()
    out = {}
    cr = _unit(T.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0)))
    cr.select("symbol", "tier", "unit", "t", "i", "slip").write_parquet(C.guard(C.DATA / "taker.parquet"))
    out["taker_rows"] = cr.height
    tf = T.filter(pl.col("cls") == "tradfi").select("symbol", "t", "i", "stype", "slip")
    tf = tf.with_columns(pl.Series("session", session_of(tf["t"].to_numpy())))
    tf.write_parquet(C.guard(C.DATA / "tf.parquet"))
    out["tf_rows"] = tf.height
    key = T.select("symbol", "i", "t", "tier", "cls")

    # 15-min peg: side rows -> decision mean (both sides costed), tiered crypto only
    P = C.load_kind("peg", ["symbol", "i", "side", "cost"]).join(key, on=["symbol", "i"], how="left")
    P = P.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
    Pd = (P.group_by("symbol", "i", "t", "tier").agg(pl.col("cost").filter(pl.col("cost").is_not_nan()).mean().alias("cost"),
                                                     pl.col("cost").filter(pl.col("cost").is_not_nan()).len().alias("n_sides"))
          .filter(pl.col("n_sides") == 2).drop("n_sides"))
    _unit(Pd).write_parquet(C.guard(C.DATA / "peg.parquet"))
    out["peg_rows"] = Pd.height
    del P, Pd
    gc.collect()

    # 4 h closes: tier at the close from the taker file (same decision index i), -1 when none
    P4 = C.load_kind("peg4h", ["symbol", "i", "side", "cost", "t"])
    P4d = (P4.group_by("symbol", "i", "t").agg(pl.col("cost").filter(pl.col("cost").is_not_nan()).mean().alias("cost"),
                                               pl.col("cost").filter(pl.col("cost").is_not_nan()).len().alias("n_sides"))
           .filter(pl.col("n_sides") == 2).drop("n_sides"))
    P4d = P4d.join(key.select("symbol", "i", "tier"), on=["symbol", "i"], how="left").with_columns(pl.col("tier").fill_null(-1))
    P4d.write_parquet(C.guard(C.DATA / "peg4h.parquet"))
    out["peg4h_rows"] = P4d.height
    del P4, P4d
    gc.collect()

    # stops: one row per triggered simulation (decision x side x k), trigger time t = DAY0 + 3 s x j
    for kind in ("stop", "stop_mid"):
        parts = []
        for f in sorted((C.MEAS / kind).glob("*.parquet")):
            s = pl.read_parquet(f, columns=["symbol", "i", "side", "k", "j", "slip"]).filter(pl.col("j") >= 0)
            parts.append(s)
        S = pl.concat(parts).join(key.select("symbol", "i", "tier", "cls"), on=["symbol", "i"], how="left")
        S = S.filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
        S = S.with_columns((CA.ms(CA.DAY0) + pl.col("j") * CA.S3).alias("t"))
        _unit(S.select("symbol", "tier", "i", "side", "k", "t", "slip")).write_parquet(C.guard(C.DATA / f"{kind}.parquet"))
        out[f"{kind}_rows"] = S.height
        del S, parts
        gc.collect()
    out["max_t"] = {k: int(pl.read_parquet(C.DATA / f"{k}.parquet", columns=["t"])["t"].max()) for k in ("taker", "tf", "peg", "peg4h", "stop", "stop_mid")}
    out["end_ms"] = C.ms(C.END)
    out["all_le_end"] = all(v <= C.ms(C.END) for v in out["max_t"].values())   # a decision at the 12-29 00:00 close has no fill (NaN)
    C.save("build.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(build()), indent=1))
    sys.exit(0)
