"""LIQPIT minute cache and hourly panel (block READER and HOURLY PANEL, registered b7f37f4).

Step 1 (heavy, governor): each UTC day partition of flow_3s (venue bybit, category linear) is read on its own with
Lake.read_asof (forward_tests._DayPartition: known_ts <= AS_OF, latest revision per key in the storage.pit_order asof-v2
order; *.parquet only, stale .tmp files skipped), 8 symbols per call, DuckDB 192 MB, then rolled up at once to minutes and
written to data/research/liqpit/min/<day>.parquet. Nothing later rereads 3 s data.

Step 2 (light): the hourly panel (spread, RV, turnover, imbalance per symbol-hour) and the U66 index minute returns from
the minute cache -> data/research/liqpit/hourly.parquet, index_1m.parquet.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots heavy --threads 1 --name liqpit_build -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.build minutes [--days 2026-11-07,...]
    .venv/Scripts/python.exe -m ai_trader.research.liqpit.build hourly
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta

import polars as pl

from ai_trader.research.liqpit import common as C

COLS3 = ["symbol", "event_ts", "buy_notional", "sell_notional", "buy_vol", "sell_vol", "n_buy", "n_sell", "mid", "spread_bps",
         "obi_l1", "obi_10", "obi_25", "depth_bid_25", "depth_ask_25", "ofi", "book_span_bps", "book_cov", "known_ts"]
BATCH = 8
DUCK_MB = "192MB"


# ====================================================================== 3 s -> 1 minute
def rollup_minutes(df3: pl.DataFrame, max_lag_s: float | None = C.MAX_LAG_S) -> pl.DataFrame:
    """flow_3s rows -> per (symbol, minute) sums (block READER). Book features are kept as sum(x * cov) and sum(cov) over
    candles where x is non-null (and, for obi_10 / obi_25 / depth25, the band lies inside book_span_bps), so hourly means are
    exact. Mirrors features.flow_anomaly.rollup_1m(grid=False) on the shared columns (D-LIQ-0 b)."""
    if df3.height == 0:
        return pl.DataFrame()
    if max_lag_s is not None:
        df3 = df3.filter(pl.col("known_ts") <= pl.col("event_ts") + timedelta(seconds=3 + max_lag_s))
    cov = pl.col("book_cov").cast(pl.Float64)
    span = pl.col("book_span_bps").cast(pl.Float64)
    d25 = (pl.col("depth_bid_25").cast(pl.Float64) + pl.col("depth_ask_25").cast(pl.Float64))

    def ws(x: pl.Expr, ok: pl.Expr, name: str) -> list[pl.Expr]:
        good = x.is_not_null() & ok
        return [(pl.when(good).then(x * cov).otherwise(None)).sum().alias(f"{name}_w"),
                cov.filter(good).sum().alias(f"{name}_c")]

    sp = pl.col("spread_bps").cast(pl.Float64)
    m = (
        df3.sort("symbol", "event_ts")
        .group_by_dynamic("event_ts", every="1m", group_by="symbol", closed="left", label="left")
        .agg(
            pl.col("buy_notional").cast(pl.Float64).sum().alias("bn"),
            pl.col("sell_notional").cast(pl.Float64).sum().alias("sn"),
            pl.col("buy_vol").cast(pl.Float64).sum().alias("bv"),
            pl.col("sell_vol").cast(pl.Float64).sum().alias("sv"),
            pl.col("n_buy").cast(pl.Int64).sum().alias("nb"),
            pl.col("n_sell").cast(pl.Int64).sum().alias("ns"),
            (pl.col("n_buy") + pl.col("n_sell")).cast(pl.Float64).sum().alias("trades"),
            pl.col("mid").drop_nulls().last().alias("mid"),
            # fa.rollup_1m's spread_bps, exactly: (x * cov).sum() / cov.filter(x.is_not_null()).sum()
            ((sp * cov).sum() / cov.filter(sp.is_not_null()).sum()).alias("spread_bps"),
            *ws(sp, pl.lit(True), "sp"),
            *ws(pl.col("obi_l1").cast(pl.Float64), pl.lit(True), "l1"),
            *ws(pl.col("obi_10").cast(pl.Float64), span >= 10, "o10"),
            *ws(pl.col("obi_25").cast(pl.Float64), span >= 25, "o25"),
            *ws(d25, span >= 25, "d25"),
            pl.col("ofi").cast(pl.Float64).sum().alias("ofi"),
            cov.sum().alias("cov"),
            pl.len().alias("n3s"),
            pl.col("known_ts").max().alias("kmax"),
        )
        .with_columns(pl.col("spread_bps").fill_nan(None))
        .rename({"event_ts": "ts"})
    )
    return m


def day_symbols(lake, day: datetime) -> list[str]:
    from ai_trader.research.forward_tests import _DayPartition

    part = _DayPartition(lake, day)
    if not part.exists():
        return []
    q = f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) WHERE known_ts <= ? ORDER BY symbol"
    return [r[0] for r in lake.con.execute(q, [C.AS_OF]).fetchall()]


def read_day(lake, day: datetime, syms: list[str]) -> pl.DataFrame:
    """Point-in-time 3 s rows of `syms` with event_ts in [day, day + 1) from that day's partition directory."""
    from ai_trader.research.forward_tests import _DayPartition

    part = _DayPartition(lake, day)
    return part.read_asof("flow_3s", C.AS_OF, symbols=syms, start=day, end=day + timedelta(days=1), filters=C.FLOW_FILTERS,
                          columns=COLS3)


def build_day(lake, day: datetime) -> dict:
    syms = day_symbols(lake, day)
    parts, n3, kmax = [], 0, None
    for i in range(0, len(syms), BATCH):
        df3 = read_day(lake, day, syms[i:i + BATCH])
        if df3.height:
            n3 += df3.height
            k = df3["known_ts"].max()
            kmax = k if kmax is None or k > kmax else kmax
            parts.append(rollup_minutes(df3))
        del df3
    if not parts:
        return {"day": day.date().isoformat(), "symbols": 0, "rows3": 0, "rows1m": 0}
    m = pl.concat(parts, how="vertical").sort("symbol", "ts")
    if kmax is not None and kmax > C.AS_OF:
        raise RuntimeError("look-ahead: known_ts > AS_OF")
    m.write_parquet(C.guard(C.MIN_DIR / f"{day.date().isoformat()}.parquet"), compression="zstd", statistics=True)
    return {"day": day.date().isoformat(), "symbols": len(syms), "rows3": n3, "rows1m": m.height,
            "kmax": str(kmax) if kmax is not None else None}


def build_minutes(days: list[datetime] | None = None) -> list[dict]:
    from ai_trader.research.forward_tests import _flow_lake

    C.MIN_DIR.mkdir(parents=True, exist_ok=True)
    lake = _flow_lake(None, DUCK_MB)
    lake.con.execute("SET threads = 1")
    if days is None:
        days, d = [], C.DAY0
        while d < C.END:
            days.append(d)
            d += timedelta(days=1)
    log = []
    for d in days:
        t = time.time()
        r = build_day(lake, d)
        r["secs"] = round(time.time() - t, 1)
        log.append(r)
        print(r, flush=True)
    import json

    p = C.out("build_minutes.jsonl")
    with p.open("a", encoding="utf-8") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    return log


# ====================================================================== minute cache readers
def minutes(symbols: list[str] | None = None, columns: list[str] | None = None) -> pl.DataFrame:
    """The minute cache (all days), optionally for some symbols / columns, sorted by symbol, ts."""
    lf = pl.scan_parquet(str(C.MIN_DIR / "*.parquet"))
    if symbols is not None:
        lf = lf.filter(pl.col("symbol").is_in(list(symbols)))
    if columns is not None:
        lf = lf.select(["symbol", "ts", *[c for c in columns if c not in ("symbol", "ts")]])
    return lf.collect().sort("symbol", "ts")


def with_returns(m: pl.DataFrame) -> pl.DataFrame:
    """Add r = ln mid(m) - ln mid(m - 1 min) where both minutes exist with a mid (null otherwise). m sorted by symbol, ts."""
    prev = m.select("symbol", (pl.col("ts") + timedelta(minutes=1)).alias("ts"), pl.col("mid").alias("_mid_prev"))
    return (m.join(prev, on=["symbol", "ts"], how="left")
            .with_columns((pl.col("mid").log() - pl.col("_mid_prev").log()).alias("r")).drop("_mid_prev"))


# ====================================================================== hourly panel
def hourly_from_minutes(m: pl.DataFrame) -> pl.DataFrame:
    """Block HOURLY PANEL from minute rows that already carry r (with_returns). One row per (symbol, hour) with any minute."""
    h = (m.with_columns(pl.col("ts").dt.truncate("1h").alias("hour"))
         .group_by("symbol", "hour")
         .agg(pl.col("sp_w").sum(), pl.col("sp_c").sum(), pl.col("cov").sum(),
              (pl.col("r") ** 2).sum().alias("rss"), pl.col("r").is_not_null().sum().alias("n_r"),
              (pl.col("bn") + pl.col("sn")).sum().alias("turn"), (pl.col("bn") - pl.col("sn")).sum().alias("dnot"),
              pl.col("n3s").sum())
         .with_columns(
             pl.when(pl.col("sp_c") > 0).then(pl.col("sp_w") / pl.col("sp_c")).otherwise(None).alias("S"),
             (pl.col("cov") >= 600).alias("valid_s"),
             (pl.col("n_r") >= 30).alias("valid_rv"),
         )
         .with_columns(
             pl.when(pl.col("valid_s") & (pl.col("S") > 0)).then(pl.col("S").log()).otherwise(None).alias("y"),
             pl.when(pl.col("valid_rv")).then((60.0 / pl.col("n_r")) * pl.col("rss")).otherwise(None).alias("RV"),
             (1.0 + pl.col("turn")).log().alias("lnT"),
             pl.when(pl.col("turn") > 0).then(pl.col("dnot").abs() / pl.col("turn")).otherwise(0.0).alias("absimb"),
         )
         .with_columns((pl.col("RV") + 1e-8).log().alias("lnRV"))
         .sort("symbol", "hour"))
    return h


def index_minutes(m: pl.DataFrame, universe=C.U66, min_n: int = 33) -> pl.DataFrame:
    """U66 equal-weight index minute return R(m) = mean of r over symbols with a return; valid iff >= min_n do."""
    return (m.filter(pl.col("symbol").is_in(list(universe)) & pl.col("r").is_not_null())
            .group_by("ts").agg(pl.col("r").mean().alias("R"), pl.len().alias("n_sym"))
            .filter(pl.col("n_sym") >= min_n).sort("ts"))


def index_hourly(ix: pl.DataFrame) -> pl.DataFrame:
    """RVm(t) = (60 / n) sum R^2 over valid minutes of the hour, valid iff n >= 45."""
    return (ix.with_columns(pl.col("ts").dt.truncate("1h").alias("hour"))
            .group_by("hour").agg((pl.col("R") ** 2).sum().alias("rss"), pl.len().alias("n"))
            .filter(pl.col("n") >= 45)
            .with_columns(((60.0 / pl.col("n")) * pl.col("rss")).alias("RVm"))
            .sort("hour"))


def build_hourly() -> dict:
    syms = sorted(pl.scan_parquet(str(C.MIN_DIR / "*.parquet")).select("symbol").unique().collect()["symbol"].to_list())
    cols = ["sp_w", "sp_c", "cov", "mid", "bn", "sn", "n3s"]
    hs, ixr = [], []
    for i in range(0, len(syms), 20):
        m = with_returns(minutes(syms[i:i + 20], cols))
        hs.append(hourly_from_minutes(m))
        ixr.append(m.filter(pl.col("symbol").is_in(list(C.U66))).select("symbol", "ts", "r"))
        del m
    h = pl.concat(hs).sort("symbol", "hour")
    h.write_parquet(C.data("hourly.parquet"))
    ix = index_minutes(pl.concat(ixr))
    ix.write_parquet(C.data("index_1m.parquet"))
    ih = index_hourly(ix)
    ih.write_parquet(C.data("index_1h.parquet"))
    return {"symbols": len(syms), "hourly_rows": h.height, "valid_s": int(h["valid_s"].sum()), "index_minutes": ix.height,
            "index_hours": ih.height}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "minutes"
    if cmd == "minutes":
        ds = None
        if "--days" in sys.argv:
            raw = sys.argv[sys.argv.index("--days") + 1].split(",")
            ds = [datetime.fromisoformat(x).replace(tzinfo=C.UTC) for x in raw]
        build_minutes(ds)
    elif cmd == "hourly":
        print(build_hourly())
