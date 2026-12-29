"""COSTAUD pass 1: one point-in-time read of every flow_3s LINEAR day partition into a compact 3 s cache
data/research/costaud/c3/<day>.parquet, sorted by symbol, ms. The MICRO cache (data/research/micro/f3/) has no depth bands
and no trade high / low, which the taker walk, the stop trigger and the peg fill need, so this pass rereads the lake once.
Its mid / spread / book_cov / notional columns are checked against the MICRO cache in D-COSTAUD-0.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name costaud_build --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.build [--days 2026-11-07,...] [--pilot]

--pilot builds the partial 2026-12-29 day (outside the test window; event_ts < 06:00 UTC, known at AS_OF) used only for
pilot standard errors in the premise step.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta

import polars as pl
import pyarrow.parquet as pq

from ai_trader.research.costaud import common as C

COLS = ["symbol", "event_ts", "mid", "low", "high", "spread_bps", "depth_bid_25", "depth_ask_25", "book_span_bps", "book_cov",
        "buy_notional", "sell_notional", "known_ts"]
BATCH = 8
DUCK_MB = "192MB"


def compact(df: pl.DataFrame) -> pl.DataFrame:
    return (df.with_columns(
        (pl.col("known_ts") > pl.col("event_ts") + timedelta(seconds=C.LATE_S)).alias("late"),
    ).select(
        "symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("mid").cast(pl.Float64),
        pl.col("low").cast(pl.Float64), pl.col("high").cast(pl.Float64), pl.col("spread_bps").cast(pl.Float32),
        pl.col("depth_bid_25").cast(pl.Float32).alias("db25"), pl.col("depth_ask_25").cast(pl.Float32).alias("da25"),
        pl.col("book_span_bps").cast(pl.Float32).alias("span"), pl.col("book_cov").cast(pl.Float32),
        pl.col("buy_notional").cast(pl.Float32).alias("bn"), pl.col("sell_notional").cast(pl.Float32).alias("sn"), "late",
    ).sort("symbol", "ms"))


def day_symbols(part) -> list[str]:
    q = (f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) "
         f"WHERE known_ts <= ? ORDER BY symbol")
    return [r[0] for r in part.con.execute(q, [C.AS_OF]).fetchall()]


def build_day(lake, day, end=None, name: str | None = None) -> dict:
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lake, day, "linear")
    out = C.C3 / f"{name or day.date().isoformat()}.parquet"
    if out.is_file():
        return {"day": day.date().isoformat(), "skipped": True}
    if not part.exists():
        return {"day": day.date().isoformat(), "symbols": 0, "rows": 0}
    syms = day_symbols(part)
    tmp = C.guard(out.with_suffix(".parquet.part"))
    w, rows, kmax, nlate = None, 0, None, 0
    for i in range(0, len(syms), BATCH):
        df = part.read_asof("flow_3s", C.AS_OF, symbols=syms[i:i + BATCH], start=day, end=end or day + timedelta(days=1),
                            filters={"venue": "bybit", "category": "linear"}, columns=COLS)
        if df.height == 0:
            continue
        k = df["known_ts"].max()
        kmax = k if kmax is None or k > kmax else kmax
        c = compact(df)
        rows += c.height
        nlate += int(c["late"].sum())
        t = c.to_arrow()
        if w is None:
            w = pq.ParquetWriter(str(tmp), t.schema, compression="zstd")
        w.write_table(t, row_group_size=28_800)
        del df, c, t
    if w is not None:
        w.close()
    if kmax is not None and kmax > C.AS_OF:
        raise RuntimeError("look-ahead: known_ts > AS_OF")
    if rows:
        tmp.replace(out)
    return {"day": day.date().isoformat(), "symbols": len(syms), "rows": rows, "late": nlate,
            "kmax": str(kmax) if kmax is not None else None}


def days():
    out, d = [], C.DAY0
    while d < C.END:
        out.append(d)
        d += timedelta(days=1)
    return out


def main(ds=None, pilot: bool = False) -> list[dict]:
    from ai_trader.research.forward_tests import _flow_lake

    lake = _flow_lake(None, DUCK_MB)
    lake.con.execute("SET threads = 1")
    log = []
    t0 = time.time()
    todo = [(C.END, C.END + timedelta(hours=6), "pilot_2026-12-29")] if pilot else [(d, None, None) for d in (ds or days())]
    for d, e, nm in todo:
        t = time.time()
        r = build_day(lake, d, e, nm)
        r["secs"] = round(time.time() - t, 1)
        log.append(r)
        print(json.dumps(r), f"{time.time() - t0:.0f}s", flush=True)
        with C.guard(C.OUT / "build_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
    return log


if __name__ == "__main__":
    ds = None
    if "--days" in sys.argv:
        from datetime import datetime

        ds = [datetime.fromisoformat(x).replace(tzinfo=C.UTC) for x in sys.argv[sys.argv.index("--days") + 1].split(",")]
    main(ds, pilot="--pilot" in sys.argv)
