"""EXECV1C flow_3s extraction (read-only on the lake, one UTC day per DuckDB query; flow_3s OOMs otherwise).

For the six v1c coins, per day:
  * the 3 s candles in [t - 3 s, t + 60 min) around every 4h close t (F3 touch-level fill model, holdout only);
  * 5m bars DERIVED from the 3 s trade prints (low = min low, high = max high, close = last close) for the F5 model where
    the BOS / GEO 5m caches end (2026-11-25). A 5m bucket needs >= 90 of its 100 candles, else it is left out (uncovered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name execv1c_flow -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.execv1c.flow
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.execv1c import common as C

LAKE = C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
COLS = "symbol, epoch_ms(event_ts) AS ms, low, high, close, mid, spread_bps, book_cov"


def days() -> list[str]:
    return sorted(p.name.split("=", 1)[1] for p in LAKE.glob("date=*") if any(p.glob("*.parquet")))


def read_day(con, day: str) -> pl.DataFrame:
    files = sorted((LAKE / f"date={day}").glob("*.parquet"))
    lst = ", ".join(f"'{f.as_posix()}'" for f in files)
    syms = ", ".join(f"'{s}'" for s in C.COINS)
    q = f"SELECT {COLS} FROM read_parquet([{lst}], union_by_name=true) WHERE symbol IN ({syms})"
    return pl.from_arrow(con.execute(q).to_arrow_table())


def derive_5m(d: pl.DataFrame) -> pl.DataFrame:
    return (d.with_columns((pl.col("ms") // C.M5 * C.M5).alias("ts"))
            .sort(["symbol", "ms"])
            .group_by(["symbol", "ts"]).agg(pl.col("low").min().alias("lo"), pl.col("high").max().alias("hi"),
                                            pl.col("close").drop_nulls().last().alias("c"), pl.len().alias("n"))
            .filter(pl.col("n") >= 90)
            .with_columns(pl.col("lo").fill_null(pl.col("c")), pl.col("hi").fill_null(pl.col("c")))
            .drop("n").sort(["symbol", "ts"]))


def windows(d: pl.DataFrame) -> pl.DataFrame:
    r = pl.col("ms") % C.H4
    return d.filter((r >= C.H4 - C.S3) | (r < 3_600_000)).sort(["symbol", "ms"])


def run() -> dict:
    import duckdb

    C.OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='450MB'; SET threads=1; SET preserve_insertion_order=false")
    w_parts, m_parts, log = [], [], []
    t0 = time.time()
    for day in days():
        d = read_day(con, day)
        w_parts.append(windows(d))
        m_parts.append(derive_5m(d))
        log.append({"day": day, "rows": d.height, "symbols": d["symbol"].n_unique()})
        print(json.dumps(log[-1]), f"{time.time() - t0:.0f}s", flush=True)
        del d
    W = pl.concat(w_parts, how="vertical_relaxed")
    M = pl.concat(m_parts, how="vertical_relaxed").unique(["symbol", "ts"], keep="last").sort(["symbol", "ts"])
    W.write_parquet(C.OUT / "flow_windows.parquet")
    M.write_parquet(C.OUT / "flow_m5.parquet")
    meta = {"days": [x["day"] for x in log], "window_rows": W.height, "m5_rows": M.height, "log": log}
    (C.OUT / "flow_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_windows(sym: str) -> dict | None:
    p = C.OUT / "flow_windows.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p).filter(pl.col("symbol") == sym).sort("ms")
    return {k: d[c].to_numpy().astype(np.int64 if c == "ms" else float) for k, c in
            (("ms", "ms"), ("lo", "low"), ("hi", "high"), ("c", "close"), ("mid", "mid"), ("sp", "spread_bps"), ("cov", "book_cov"))}


def load_m5_flow(sym: str) -> pl.DataFrame | None:
    p = C.OUT / "flow_m5.parquet"
    if not p.exists():
        return None
    return pl.read_parquet(p).filter(pl.col("symbol") == sym).select("ts", "lo", "hi", "c").sort("ts")


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in run().items() if k != "log"}), file=sys.stdout)
