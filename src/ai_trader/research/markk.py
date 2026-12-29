"""Bybit 1m mark-price klines for the desk's core coins (META3 data-gap item 5; DATAOPS 2026-12-29).

Question it serves: should exchange-side stops trigger on MarkPrice or LastPrice (mark vs last paths around stop levels;
last comes from flow_3s / the trade archive). Data preparation only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.markk update [--start 2026-11-01]

  -> data/research/markk/<SYM>.parquet    ts (minute open, ms UTC), open, high, low, close   (mark price; no volume)
     data/research/markk/log.jsonl

Symbols: settings.yaml live.symbols' 23 long-history research perps (the desk's continuous core) + XAUUSDT and TSLAUSDT
(the TradFi names whose stops the desk has used). Only closed minutes are kept (open + 60 s <= now). Incremental: each
file is extended from its last row. Public /v5/market/mark-price-kline, no keys, shared 8 req/s bucket (allperp.RATE).
Never written into data/lake.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime

import polars as pl

from ai_trader.core.config import load
from ai_trader.research import allperp as ap

OUT = ap.aw.ROOT / "data" / "research" / "markk"
M1 = 60_000
EXTRA = ["XAUUSDT", "TSLAUSDT"]
SCHEMA = {"ts": pl.Int64, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64}


def symbols() -> list[str]:
    return list(load().settings["live"]["symbols"][:23]) + EXTRA


def mark_1m(sym: str, lo: int, hi: int) -> pl.DataFrame:
    rows, s = [], (lo // M1) * M1
    while s < hi:
        e = min(s + 1000 * M1, hi) - 1
        rows += ap.get("/v5/market/mark-price-kline", {"category": "linear", "symbol": sym, "interval": "1", "start": s, "end": e,
                                                        "limit": 1000})["list"]
        s = e + 1
    d = pl.DataFrame({k: [float(x[j]) if j else int(x[0]) for x in rows] for j, k in enumerate(SCHEMA)}, schema=SCHEMA)
    return d.filter((pl.col("ts") >= lo) & (pl.col("ts") + M1 <= hi)).unique("ts").sort("ts")


def update(start: str = "2026-11-01", log=print) -> dict:
    now = int(time.time() * 1000)
    lo0 = int(datetime.fromisoformat(start).replace(tzinfo=UTC).timestamp() * 1000)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for sym in symbols():
        p = OUT / f"{sym}.parquet"
        old = pl.read_parquet(p) if p.exists() else None
        lo = int(old["ts"].max()) + M1 if old is not None and old.height else lo0
        d = mark_1m(sym, lo, now)
        if old is not None:
            d = pl.concat([old, d], how="vertical").unique("ts", keep="first").sort("ts")
        tmp = p.with_suffix(".parquet.tmp")
        d.write_parquet(tmp, compression="zstd")
        tmp.replace(p)
        exp = (now // M1 * M1 - M1 - max(lo0, int(d["ts"].min()))) // M1 + 1 if d.height else 0
        res[sym] = {"rows": d.height, "expected_minutes": int(exp), "first": int(d["ts"].min()) if d.height else None,
                    "last": int(d["ts"].max()) if d.height else None, "mb": round(p.stat().st_size / 1e6, 3)}
        log(f"{sym}: {d.height} rows ({res[sym]['mb']} MB)")
    rec = {"as_of": datetime.fromtimestamp(now / 1000, UTC).isoformat(timespec="seconds"), "start": start,
           "mb": round(sum(v["mb"] for v in res.values()), 2), "symbols": res}
    with (OUT / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv=None) -> int:
    a = argparse.ArgumentParser(prog="markk")
    a.add_argument("cmd", choices=["update"])
    a.add_argument("--start", default="2026-11-01")
    x = a.parse_args(argv)
    r = update(x.start)
    print(json.dumps({"as_of": r["as_of"], "mb": r["mb"], "n": len(r["symbols"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
