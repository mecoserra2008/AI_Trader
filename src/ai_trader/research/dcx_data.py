"""DCX data: 5m klines for the ALTWK universe (778 Bybit USDT crypto perps, 276 delisted) and 1m klines for T1 (BTC, ETH).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_data k5 [--threads 6]    -> data/research/dcx/raw/k5/<SYM>.parquet
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_data k1                  -> data/research/dcx/raw/k1/{BTC,ETH}USDT.parquet

Reuses the ALTWK universe (data/research/altwk/universe.json, Trading AND Closed instruments, crypto only; SPY / stock / ETF /
commodity / FX perps, gold tokens and stablecoins excluded) and its 15m klines, funding and 4h OI. Public endpoints only, no keys.
A kline is final at its close (open + bar length). Resumable: a symbol whose file exists is skipped.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A

OUT = A.ROOT / "data" / "research" / "dcx"
RAW = OUT / "raw"
M1 = 60_000
M5 = 300_000
HI_MS = int(datetime(2026, 12, 18, 21, 0, tzinfo=UTC).timestamp() * 1000)   # same right edge as the ALTWK cache
T1 = ("BTCUSDT", "ETHUSDT")
SCHEMA = {"ts": pl.Int64, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
          "volume": pl.Float64, "turnover": pl.Float64}


def kline(sym: str, lo: int, hi: int, step: int) -> pl.DataFrame:
    """All closed bars with open in [lo, hi). Forward pagination, 1000 bars per call; each page is converted to a numpy
    array immediately (a 2-year 5m history is ~12 MB instead of ~150 MB of Python lists)."""
    iv = {M1: "1", M5: "5"}[step]
    pages, s = [], (lo // step) * step
    while s < hi:
        e = min(s + 1000 * step, hi) - 1
        r = A.get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": iv, "start": s, "end": e, "limit": 1000})["list"]
        if r:
            pages.append(np.array([[float(v) for v in x[:7]] for x in r], dtype=np.float64))
        s = e + 1
    a = np.vstack(pages) if pages else np.zeros((0, 7))
    d = pl.DataFrame({"ts": a[:, 0].astype(np.int64), "open": a[:, 1], "high": a[:, 2], "low": a[:, 3], "close": a[:, 4],
                      "volume": a[:, 5], "turnover": a[:, 6]}, schema=SCHEMA)
    return d.filter((pl.col("ts") >= lo) & (pl.col("ts") + step <= hi)).unique("ts").sort("ts")


def _one(kind: str, r: dict) -> tuple[str, int]:
    sym = r["symbol"]
    p = RAW / kind / f"{sym}.parquet"
    if p.exists() and p.stat().st_size > 0:
        return sym, -1
    lo = max(A.START_MS, r["launch_ms"])
    hi = min(r["end_ms"], HI_MS)
    step = M1 if kind == "k1" else M5
    d = kline(sym, lo, hi, step) if hi > lo else pl.DataFrame(schema=SCHEMA)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    d.write_parquet(tmp)
    tmp.replace(p)
    return sym, d.height


def download(kind: str, threads: int) -> None:
    u = A.universe()["symbols"]
    rows = [u[s] for s in T1] if kind == "k1" else list(u.values())
    A.refuse_spy([r["symbol"] for r in rows])
    log = OUT / f"download_{kind}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    with ThreadPoolExecutor(threads) as ex, log.open("a", encoding="utf-8") as lg:
        futs = {ex.submit(_one, kind, r): r["symbol"] for r in rows}
        for fu in as_completed(futs):
            n += 1
            try:
                s, h = fu.result()
                lg.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(rows)} {s} {h}\n")
            except Exception as e:  # noqa: BLE001 - logged, retried on the next run
                lg.write(f"{datetime.now(UTC):%H:%M:%S} {n}/{len(rows)} {futs[fu]} ERROR {e!r}\n")
            lg.flush()
    print(f"{kind}: {n} symbols in {time.time() - t0:.0f}s")


def load(sym: str, kind: str) -> pl.DataFrame | None:
    p = (A.RAW / "k15" / f"{sym}.parquet") if kind == "k15" else (RAW / kind / f"{sym}.parquet")
    if not p.exists():
        return None
    return pl.read_parquet(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["k5", "k1"])
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    A.BYBIT_RATE.dt = 1.0 / 45.0
    download(a.kind, a.threads)


if __name__ == "__main__":
    main()
