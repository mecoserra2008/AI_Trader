"""COSTREP pass 1: point-in-time compact caches from the lake (one day partition at a time, Lake.read_asof at AS_OF).

    m1/<day>.parquet  flow_1m LINEAR: symbol, ms (minute start), mid, low, high, spread_bps, db25, da25, span, book_cov
    s3/<day>.parquet  flow_3s SPOT in COSTAUD's c3 format (costaud.build.compact), all collected spot pairs

    light:  G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name costrep_m1 --"
            PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.build m1
    heavy:  G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name costrep_s3 --"
            PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.build s3

Idempotent (existing day files are skipped). Never writes to data/lake.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta

import polars as pl
import pyarrow.parquet as pq

from ai_trader.research.costrep import common as C

M1_COLS = ["symbol", "event_ts", "mid", "low", "high", "spread_bps", "depth_bid_25", "depth_ask_25", "book_span_bps", "book_cov",
           "known_ts"]
S3_COLS = ["symbol", "event_ts", "mid", "low", "high", "spread_bps", "depth_bid_25", "depth_ask_25", "book_span_bps", "book_cov",
           "buy_notional", "sell_notional", "known_ts"]
BATCH = 40
DUCK_MB = "256MB"


class DayDir:
    """Lake.read_asof restricted to one hive day directory of a flow table (flow_1m or flow_3s) and category."""

    def __init__(self, lake, table: str, day, category: str):
        self._lake = lake
        self._table = table
        self._dir = lake.root / table / "venue=bybit" / f"category={category}" / f"date={day.date().isoformat()}"

    def __getattr__(self, name):
        return getattr(self._lake, name)

    def exists(self) -> bool:
        return self._dir.is_dir() and any(self._dir.glob("*.parquet"))

    def _glob(self, table: str) -> str:
        assert table == self._table, table
        return self._dir.as_posix() + "/*.parquet"

    def read_asof(self, table, as_of, **kw):
        from ai_trader.storage.lake import Lake

        return Lake.read_asof(self, table, as_of, **kw)

    def symbols(self, as_of) -> list[str]:
        q = (f"SELECT DISTINCT symbol FROM read_parquet('{self._glob(self._table)}', union_by_name = true) "
             f"WHERE known_ts <= ? ORDER BY symbol")
        return [r[0] for r in self._lake.con.execute(q, [as_of]).fetchall()]


def compact_m1(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(
        "symbol", pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("mid").cast(pl.Float64), pl.col("low").cast(pl.Float64),
        pl.col("high").cast(pl.Float64), pl.col("spread_bps").cast(pl.Float32), pl.col("depth_bid_25").cast(pl.Float32).alias("db25"),
        pl.col("depth_ask_25").cast(pl.Float32).alias("da25"), pl.col("book_span_bps").cast(pl.Float32).alias("span"),
        pl.col("book_cov").cast(pl.Float32), pl.col("known_ts").dt.epoch("ms").alias("k_ms"),
    ).sort("symbol", "ms")


def days():
    out, d = [], C.DAY0
    while d < C.END:
        out.append(d)
        d += timedelta(days=1)
    return out


def build_day(lake, kind: str, day) -> dict:
    from ai_trader.research.costaud.build import compact

    table, cat, od, cols = (("flow_1m", "linear", C.M1, M1_COLS) if kind == "m1" else ("flow_3s", "spot", C.S3C, S3_COLS))
    out = od / f"{day.date().isoformat()}.parquet"
    if out.is_file():
        return {"day": day.date().isoformat(), "skipped": True}
    part = DayDir(lake, table, day, cat)
    if not part.exists():
        return {"day": day.date().isoformat(), "symbols": 0, "rows": 0}
    syms = part.symbols(C.AS_OF)
    tmp = C.guard(out.with_suffix(".parquet.part"))
    w, rows, kmax = None, 0, None
    for i in range(0, len(syms), BATCH):
        df = part.read_asof(table, C.AS_OF, symbols=syms[i:i + BATCH], start=day, end=day + timedelta(days=1),
                            filters={"venue": "bybit", "category": cat}, columns=cols)
        if df.height == 0:
            continue
        k = df["known_ts"].max()
        kmax = k if kmax is None or k > kmax else kmax
        c = compact_m1(df) if kind == "m1" else compact(df)
        rows += c.height
        t = c.to_arrow()
        if w is None:
            w = pq.ParquetWriter(str(tmp), t.schema, compression="zstd")
        w.write_table(t, row_group_size=28_800 if kind == "s3" else 1_440)
        del df, c, t
    if w is not None:
        w.close()
    if kmax is not None and kmax > C.AS_OF:
        raise RuntimeError("look-ahead: known_ts > AS_OF")
    if rows:
        tmp.replace(out)
    return {"day": day.date().isoformat(), "symbols": len(syms), "rows": rows, "kmax": str(kmax) if kmax is not None else None}


def main(kind: str) -> list[dict]:
    from ai_trader.research.forward_tests import _flow_lake

    lake = _flow_lake(None, DUCK_MB)
    lake.con.execute("SET threads = 1")
    log, t0 = [], time.time()
    for d in days():
        t = time.time()
        r = build_day(lake, kind, d)
        r["secs"] = round(time.time() - t, 1)
        log.append(r)
        print(json.dumps(r), f"{time.time() - t0:.0f}s", flush=True)
        with C.guard(C.OUT / f"build_{kind}_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
    return log


if __name__ == "__main__":
    main(sys.argv[1])
