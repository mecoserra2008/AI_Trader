"""SCALE panels from lake flow_1m (block SCALE header: SYMBOL-DAY QUANTITIES). One UTC day partition at a time through
Lake.read_asof (AS_OF), so peak memory is one day (~343k rows).

Outputs (data/research/scale/):
  day_panel.parquet   symbol-day: rows, valid depth minutes, y_d = median ln D100, D25 arm, turnover rate, RV_d from
                      hour-end mids, quoted-spread sums, median mid
  hour_panel.parquet  symbol-hour: rows, valid depth minutes, y_h, notional, 1-minute return sums (H-SCALE-5)
  mkt_min.parquet     equal-weight crypto index minute return and symbol count (H-SCALE-5 market RV)

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name scale_panel -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.panel
"""

from __future__ import annotations

import sys
import time
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research.scale import common as C


def minute_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Per-minute derived columns: validity flags, ln D100 / ln D25, notional, 1-minute log mid return (consecutive
    minutes only), hour and minute-of-hour."""
    cov = pl.col("book_cov").cast(pl.Float64)
    span = pl.col("book_span_bps").cast(pl.Float64)
    d100 = pl.col("depth_bid_100").cast(pl.Float64) + pl.col("depth_ask_100").cast(pl.Float64)
    d25 = pl.col("depth_bid_25").cast(pl.Float64) + pl.col("depth_ask_25").cast(pl.Float64)
    v100 = (cov >= 0.9) & (span >= 100) & d100.is_not_null() & (d100 > 0)
    v25 = (cov >= 0.9) & (span >= 25) & d25.is_not_null() & (d25 > 0)
    mid = pl.when(pl.col("mid") > 0).then(pl.col("mid").cast(pl.Float64)).otherwise(None)
    f = (df.sort("symbol", "event_ts")
         .with_columns(v100.fill_null(False).alias("v100"), v25.fill_null(False).alias("v25"),
                       pl.when(v100).then(d100.log()).otherwise(None).alias("ld100"),
                       pl.when(v25).then(d25.log()).otherwise(None).alias("ld25"),
                       (pl.col("buy_notional").cast(pl.Float64).fill_null(0) + pl.col("sell_notional").cast(pl.Float64).fill_null(0)).alias("notional"),
                       mid.alias("m"),
                       pl.col("event_ts").dt.truncate("1h").alias("hour"),
                       pl.col("event_ts").dt.minute().alias("mi"))
         .with_columns(pl.col("m").shift(1).over("symbol").alias("m_prev"),
                       pl.col("event_ts").shift(1).over("symbol").alias("ts_prev")))
    gap = (pl.col("event_ts") - pl.col("ts_prev")).dt.total_seconds()
    f = f.with_columns(pl.when((gap == 60) & pl.col("m").is_not_null() & pl.col("m_prev").is_not_null())
                       .then((pl.col("m") / pl.col("m_prev")).log()).otherwise(None).alias("r1"))
    sp = pl.col("spread_bps").cast(pl.Float64)
    f = f.with_columns(pl.when(sp.is_not_null() & (cov > 0)).then(sp * cov).otherwise(None).alias("sp_wx"),
                       pl.when(sp.is_not_null() & (cov > 0)).then(cov).otherwise(None).alias("sp_cx"))
    return f


def day_hour_rv(f: pl.DataFrame) -> pl.DataFrame:
    """RV_d from hour-end mids (row at minute :59 with a mid), consecutive hours only: n_hr, sum r_h^2 per symbol."""
    he = f.filter((pl.col("mi") == 59) & pl.col("m").is_not_null()).select("symbol", "hour", "m").sort("symbol", "hour")
    he = he.with_columns(pl.col("m").shift(1).over("symbol").alias("mp"), pl.col("hour").shift(1).over("symbol").alias("hp"))
    he = he.filter((pl.col("hour") - pl.col("hp")).dt.total_seconds() == 3600).with_columns((pl.col("m") / pl.col("mp")).log().alias("rh"))
    return he.group_by("symbol").agg(pl.len().alias("n_hr"), (pl.col("rh") ** 2).sum().alias("s_rh2"))


def build_day(day: date, crypto: set[str]) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    df = C.read_flow1m_day(day)
    if df.height == 0:
        return pl.DataFrame(), pl.DataFrame(), pl.DataFrame(), {"day": day.isoformat(), "rows": 0}
    kmax = df["known_ts"].max()
    f = minute_frame(df.drop("known_ts"))
    d = f.group_by("symbol").agg(
        pl.len().alias("n_rows"), pl.col("v100").sum().alias("n_dv"), pl.col("ld100").median().alias("y_d"),
        pl.col("v25").sum().alias("n_dv25"), pl.col("ld25").median().alias("y25_d"),
        pl.col("notional").sum().alias("not_sum"), pl.col("sp_wx").sum().alias("sp_w"), pl.col("sp_cx").sum().alias("sp_c"),
        pl.col("m").median().alias("mid_med"))
    d = d.join(day_hour_rv(f), on="symbol", how="left").with_columns(pl.lit(day).alias("day"))
    d = d.with_columns((pl.col("not_sum") * 1440 / pl.col("n_rows")).alias("T_d"),
                       pl.when(pl.col("n_hr") >= C.MIN_DAY_HRET).then((24 / pl.col("n_hr") * pl.col("s_rh2")).sqrt()).otherwise(None).alias("RV_d"))
    h = f.group_by("symbol", "hour").agg(
        pl.len().alias("n_rows"), pl.col("v100").sum().alias("n_dv"), pl.col("ld100").median().alias("y_h"),
        pl.col("notional").sum().alias("not_h"), pl.col("r1").count().alias("n_r1"), (pl.col("r1") ** 2).sum().alias("s_r12"))
    mk = (f.filter(pl.col("symbol").is_in(list(crypto)) & pl.col("r1").is_not_null())
          .group_by("event_ts").agg(pl.col("r1").mean().alias("idx_r"), pl.len().alias("n_sym")).sort("event_ts"))
    info = {"day": day.isoformat(), "rows": df.height, "symbols": d.height, "kmax": str(kmax)}
    return d, h, mk, info


def build() -> dict:
    inst = C.instruments()
    crypto = set(inst.filter(pl.col("symbol_type").fill_null("") == "")["symbol"].to_list())
    D, H, M, log = [], [], [], []
    t0 = time.time()
    for day in C.days():
        d, h, mk, info = build_day(day, crypto)
        log.append(info)
        print(info, f"{time.time() - t0:.0f}s", flush=True)
        if d.height:
            D.append(d)
            H.append(h)
            M.append(mk)
    dp = pl.concat(D, how="diagonal_relaxed").with_columns(pl.col("symbol").is_in(list(crypto)).alias("crypto"))
    hp = pl.concat(H, how="diagonal_relaxed").with_columns(pl.col("symbol").is_in(list(crypto)).alias("crypto"))
    mp = pl.concat(M, how="diagonal_relaxed")
    dp.write_parquet(C.guard(C.OUT / "day_panel.parquet"))
    hp.write_parquet(C.guard(C.OUT / "hour_panel.parquet"))
    mp.write_parquet(C.guard(C.OUT / "mkt_min.parquet"))
    inst.write_parquet(C.guard(C.OUT / "instruments.parquet"))
    C.save("panel_log.json", {"days": log, "n_crypto": len(crypto), "secs": time.time() - t0})
    return {"days": len(log), "rows_day_panel": dp.height, "rows_hour_panel": hp.height}


if __name__ == "__main__":
    print(build())
    sys.exit(0)
