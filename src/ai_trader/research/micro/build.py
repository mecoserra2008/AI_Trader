"""MICRO pass 1 (block READER, registered 82a5790): one point-in-time read of every flow_3s day partition (linear and spot)
into a compact 3 s cache data/research/micro/f3/<category>/<day>.parquet, sorted by symbol, event_ts. Nothing later rereads
lake 3 s data.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name micro_build --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.micro.build [--days 2026-11-07,...]
"""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta

import polars as pl
import pyarrow.parquet as pq

from ai_trader.research.micro import common as C

COLS = ["symbol", "event_ts", "mid", "ofi", "book_cov", "spread_bps", "buy_notional", "sell_notional", "n_buy", "n_sell",
        "book_updates", "known_ts"]
BATCH = 8
DUCK_MB = "192MB"


def compact(df: pl.DataFrame) -> pl.DataFrame:
    """Lake 3 s rows -> cache rows (block READER columns)."""
    return (df.with_columns(
        (pl.col("known_ts") > pl.col("event_ts") + timedelta(seconds=C.LATE_S)).alias("late"),
        (pl.col("n_buy").cast(pl.Int32) + pl.col("n_sell").cast(pl.Int32)).alias("n_trades"),
    ).select(
        "symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("mid").cast(pl.Float64),
        pl.col("ofi").cast(pl.Float32), pl.col("book_cov").cast(pl.Float32), pl.col("spread_bps").cast(pl.Float32),
        pl.col("buy_notional").cast(pl.Float32).alias("bn"), pl.col("sell_notional").cast(pl.Float32).alias("sn"),
        "n_trades", pl.col("book_updates").cast(pl.Int32).alias("bu"), "late",
    ).sort("symbol", "ms"))


def day_symbols(part) -> list[str]:
    q = (f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) "
         f"WHERE known_ts <= ? ORDER BY symbol")
    return [r[0] for r in part.con.execute(q, [C.AS_OF]).fetchall()]


def build_day(lake, day, cat: str) -> dict:
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lake, day, cat)
    out = C.F3 / cat / f"{day.date().isoformat()}.parquet"
    if out.is_file():
        return {"cat": cat, "day": day.date().isoformat(), "skipped": True}
    if not part.exists():
        return {"cat": cat, "day": day.date().isoformat(), "symbols": 0, "rows": 0}
    syms = day_symbols(part)
    tmp = C.guard(out.with_suffix(".parquet.part"))
    w, rows, kmax, nlate = None, 0, None, 0
    for i in range(0, len(syms), BATCH):
        df = part.read_asof("flow_3s", C.AS_OF, symbols=syms[i:i + BATCH], start=day, end=day + timedelta(days=1),
                            filters={"venue": "bybit", "category": cat}, columns=COLS)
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
    return {"cat": cat, "day": day.date().isoformat(), "symbols": len(syms), "rows": rows, "late": nlate,
            "kmax": str(kmax) if kmax is not None else None}


def days():
    out, d = [], C.DAY0
    while d < C.END:
        out.append(d)
        d += timedelta(days=1)
    return out


def main(ds=None) -> list[dict]:
    from ai_trader.research.forward_tests import _flow_lake

    lake = _flow_lake(None, DUCK_MB)
    lake.con.execute("SET threads = 1")
    log = []
    t0 = time.time()
    for d in ds or days():
        for cat in ("linear", "spot"):
            t = time.time()
            r = build_day(lake, d, cat)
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
    main(ds)
