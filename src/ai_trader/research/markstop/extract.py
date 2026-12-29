"""MARKSTOP pass 1: a 25-coin 3 s last-price extract from the flow_3s archive (read-only), one file per day:
data/research/markstop/x3/<day>.parquet with symbol, ms (candle open), h, l (trade high / low; null without trades),
c (close, carried forward by the collector) and late (known_ts > event_ts + 63 s). Rows with known_ts > AS_OF are refused.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name markstop_extract --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.markstop.extract
"""

from __future__ import annotations

import json
import sys

import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ai_trader.research.markstop import common as C


def build_day(day_dir, syms: list[str]) -> dict:
    day = day_dir.name.split("=", 1)[1]
    out = C.X3 / f"{day}.parquet"
    if out.is_file():
        return {"day": day, "skipped": True}
    dset = ds.dataset(sorted(str(p) for p in day_dir.glob("*.parquet")), format="parquet")
    t = dset.to_table(columns=["symbol", "event_ts", "high", "low", "close", "known_ts"], filter=ds.field("symbol").isin(syms))
    df = pl.from_arrow(t)
    del t
    kmax = df["known_ts"].max()
    if kmax is not None and kmax > C.AS_OF:
        raise RuntimeError(f"look-ahead: known_ts {kmax} > AS_OF")
    df = (df.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("high").cast(pl.Float64).alias("h"),
                    pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"),
                    ((pl.col("known_ts").dt.epoch("ms") - pl.col("event_ts").dt.epoch("ms")) > 63_000).alias("late"))
            .unique(subset=["symbol", "ms"], keep="first").sort("symbol", "ms"))
    tmp = C.guard(out.with_suffix(".parquet.part"))
    pq.write_table(df.to_arrow(), str(tmp), compression="zstd", row_group_size=28_800)
    tmp.replace(out)
    per = df.group_by("symbol").agg(pl.len().alias("rows"), pl.col("h").is_null().sum().alias("no_trade"), pl.col("late").sum().alias("late"))
    return {"day": day, "rows": df.height, "symbols": df["symbol"].n_unique(), "per_symbol": {r["symbol"]: [r["rows"], r["no_trade"], r["late"]] for r in per.to_dicts()}}


def main() -> None:
    syms = C.coins()
    days = sorted(p for p in C.ARCH.glob("date=*") if p.is_dir())
    log = []
    for d in days:
        r = build_day(d, syms)
        log.append(r)
        print(r["day"], r.get("rows"), r.get("symbols"), "skipped" if r.get("skipped") else "", flush=True)
    C.save("extract_log.json", {"coins": syms, "days": [r["day"] for r in log], "log": log})


if __name__ == "__main__":
    main()
    sys.exit(0)
