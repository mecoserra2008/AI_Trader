"""H-LIQ-4 / H-LIQ-4f: bar-close crowding. Trend-side implementation shortfall and aligned taker imbalance in the 10 minutes
after each 4h close vs the matched mid-bar 10 minutes of the same bar. Block LIQPIT, registered b7f37f4.

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.liq4
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.liqpit import common as C

COLS = ["symbol", "ts", "mid", "bn", "sn", "bv", "sv", "nb", "ns"]
WIN = 10            # minutes
MID_OFF = 120       # mid-bar window offset (minutes into the bar)


def _day_file(d: date):
    p = C.MIN_DIR / f"{d.isoformat()}.parquet"
    return p if p.exists() else None


def windows_day(d: date) -> pl.DataFrame:
    """One row per (symbol, bar start C on day d, kind in {close, mid}) with the window's trend sign s, trend-side shortfall IS
    (bp), aligned imbalance A and signed 10-minute mid drift (bp)."""
    fs = [f for f in (_day_file(d - timedelta(days=1)), _day_file(d)) if f is not None]
    if _day_file(d) is None:
        return pl.DataFrame()
    m = pl.concat([pl.read_parquet(f, columns=COLS) for f in fs], how="vertical")
    m = m.with_columns(pl.col("ts").dt.cast_time_unit("ms"))
    day0 = np.datetime64(d.isoformat(), "ms")
    cur = m.filter(pl.col("ts").dt.date() == d)
    off = ((cur["ts"].dt.hour() % 4) * 60 + cur["ts"].dt.minute()).alias("off")
    cur = cur.with_columns(off, pl.col("ts").dt.truncate("4h").alias("bar"))
    cur = cur.with_columns(pl.when(pl.col("off") < WIN).then(pl.lit("close"))
                           .when((pl.col("off") >= MID_OFF) & (pl.col("off") < MID_OFF + WIN)).then(pl.lit("mid"))
                           .otherwise(None).alias("kind")).filter(pl.col("kind").is_not_null())
    agg = cur.group_by("symbol", "bar", "kind").agg(pl.col("bn").sum(), pl.col("sn").sum(), pl.col("bv").sum(), pl.col("sv").sum(),
                                                     pl.col("nb").sum(), pl.col("ns").sum())
    agg = agg.with_columns(pl.when(pl.col("kind") == "close").then(pl.col("bar")).otherwise(pl.col("bar") + timedelta(minutes=MID_OFF)).alias("tau"))
    mids = m.select("symbol", "ts", "mid").filter(pl.col("mid").is_not_null())

    def mid_at(df: pl.DataFrame, shift: timedelta, name: str) -> pl.DataFrame:
        # mid(x) = mid of the minute ending at x = minute row labelled x - 1 min
        k = mids.rename({"ts": "_k", "mid": name})
        return df.with_columns((pl.col("tau") + shift - timedelta(minutes=1)).alias("_k")).join(k, on=["symbol", "_k"], how="left").drop("_k")

    agg = mid_at(agg, timedelta(0), "mid0")
    agg = mid_at(agg, -timedelta(hours=4), "mid_m4h")
    agg = mid_at(agg, timedelta(minutes=WIN), "mid10")
    agg = agg.with_columns((pl.col("mid0").log() - pl.col("mid_m4h").log()).sign().alias("s"))
    agg = agg.with_columns(
        pl.when(pl.col("s") > 0).then(pl.col("bn") / pl.col("bv")).when(pl.col("s") < 0).then(pl.col("sn") / pl.col("sv")).otherwise(None).alias("vwap_side"),
        pl.when(pl.col("s") > 0).then(pl.col("nb")).when(pl.col("s") < 0).then(pl.col("ns")).otherwise(0).alias("n_side"),
    )
    agg = agg.with_columns(
        pl.when((pl.col("n_side") >= 3) & (pl.col("s") != 0) & pl.col("mid0").is_not_null())
        .then(pl.col("s") * (pl.col("vwap_side") / pl.col("mid0") - 1) * 1e4).otherwise(None).alias("IS"),
        pl.when(((pl.col("bn") + pl.col("sn")) > 0) & (pl.col("s") != 0) & pl.col("s").is_not_null())
        .then(pl.col("s") * (pl.col("bn") - pl.col("sn")) / (pl.col("bn") + pl.col("sn"))).otherwise(None).alias("A"),
        pl.when((pl.col("s") != 0) & pl.col("mid10").is_not_null())
        .then(pl.col("s") * (pl.col("mid10").log() - pl.col("mid0").log()) * 1e4).otherwise(None).alias("drift"),
    )
    del day0
    return agg.select("symbol", "bar", "kind", "s", "IS", "A", "drift", "n_side")


def pairs(w: pl.DataFrame) -> pl.DataFrame:
    c = w.filter(pl.col("kind") == "close").drop("kind")
    m = w.filter(pl.col("kind") == "mid").drop("kind")
    p = c.join(m, on=["symbol", "bar"], how="inner", suffix="_m")
    return p.with_columns((pl.col("IS") - pl.col("IS_m")).alias("dIS"), (pl.col("A") - pl.col("A_m")).alias("dA"),
                          (pl.col("drift") - pl.col("drift_m")).alias("dDrift"))


def per_bar(p: pl.DataFrame, col: str, how: str = "mean", min_sym: int = 5) -> pl.DataFrame:
    g = p.filter(pl.col(col).is_not_null() & pl.col(col).is_finite())
    agg = pl.col(col).mean() if how == "mean" else pl.col(col).median()
    return g.group_by("bar").agg(agg.alias("v"), pl.len().alias("k")).filter(pl.col("k") >= min_sym).sort("bar")


def test(p: pl.DataFrame, col: str, how: str = "mean") -> dict:
    out = {}
    for part in ("A", "B"):
        q = p.filter((pl.col("bar") < C.SPLIT) if part == "A" else (pl.col("bar") >= C.SPLIT))
        b = per_bar(q, col, how)
        out[part] = {"n_bars": b.height, "n_pairs": int(b["k"].sum()) if b.height else 0, "dm": C.dm(b["v"].to_numpy(), 6)}
    return out


def run() -> dict:
    ds = sorted(date.fromisoformat(f.stem) for f in C.MIN_DIR.glob("*.parquet"))
    w = pl.concat([x for x in (windows_day(d) for d in ds) if x.height], how="vertical")
    w.write_parquet(C.out("liq4_windows.parquet"))
    p = pairs(w)
    p.write_parquet(C.out("liq4_pairs.parquet"))
    nodup = p.filter(~((pl.col("bar") >= C.DUP0) & (pl.col("bar") < C.DUP1)))
    u66 = p.filter(pl.col("symbol").is_in(list(C.U66)))
    res = {"H-LIQ-4": test(p, "dIS"), "H-LIQ-4f": test(p, "dA"), "robust": {}}
    for col in ("dIS", "dA"):
        res["robust"][col] = {"median": test(p, col, "median"), "u66": test(u66, col), "no_dup_window": test(nodup, col),
                              "by_close_hour": {int(hh): test(p.filter(pl.col("bar").dt.hour() == hh), col)["B"]["dm"].get("mean")
                                                for hh in (0, 4, 8, 12, 16, 20)}}
    lv = {}
    for part in ("A", "B"):
        q = p.filter((pl.col("bar") < C.SPLIT) if part == "A" else (pl.col("bar") >= C.SPLIT))
        lv[part] = {k: float(q[k].drop_nulls().drop_nans().mean()) if q[k].drop_nulls().len() else None
                    for k in ("IS", "IS_m", "A", "A_m", "drift", "drift_m")}
        lv[part]["drift_dm"] = C.dm(per_bar(q, "dDrift")["v"].to_numpy(), 6)
    res["levels_descriptive"] = lv
    C.save("liq4.json", res)
    return res


if __name__ == "__main__":
    import json

    print(json.dumps(C.jsonable(run()), indent=1)[:5000])
