"""RULELIVE Binance 1h cache (outside the lake): data/research/rulelive/bn/<SYM>.parquet and <SYM>_oi4h.parquet.

Per symbol, streaming one at a time:
  1. repl2.common.read_raw (all stored years) and REPL-2's registered filler rule (repl2.common.filler_mask: runs of >= 30
     flat zero-volume zero-trade 1m rows, and the post-delisting tail); filler rows are dropped first.
  2. 1h bars on the hour grid: open = first, high = max, low = min, close = last surviving minute, volume / quote_vol /
     n_trades summed, n_min = surviving minutes. An hour is DROPPED when any of its minutes was a filler row or it lies at /
     after the dead-tail start (REPL-2b's hour rule, repl2b.common.drop_mask_hours).
  3. 4h open interest: relx_data.load_metrics (known_ts = create_time + 5 min, conservative); at each 4h close T the last
     sum_open_interest with known_ts <= T.
4h bars are built at read time from four complete cached hours (frames.bn_4h). Run through the governor:

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name rulelive_cache -- \
        .venv/Scripts/python.exe -m ai_trader.research.rulelive.bncache
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.rulelive import common as C


def symbols() -> list[str]:
    from ai_trader.research.repl2 import common as R2

    return sorted(p.name for p in R2.BNK.iterdir() if p.is_dir() and R2.kline_files(p.name))


def build_symbol(sym: str) -> dict:
    from ai_trader.research.relx_data import load_metrics
    from ai_trader.research.repl2 import common as R2

    d = R2.read_raw(sym)
    if d.height == 0:
        return {"symbol": sym, "rows": 0}
    ts = d["ts"].to_numpy()
    mask, cnt = R2.filler_mask(ts, d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                               d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy())
    bad_hours = np.unique(ts[mask] // C.H1)
    d = d.filter(~pl.Series(mask))
    del ts, mask
    h = (d.with_columns((pl.col("ts") // C.H1 * C.H1).alias("h"))
         .group_by("h", maintain_order=True)
         .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.col("volume").sum(),
              pl.col("quote_vol").sum(), pl.col("n_trades").sum(), pl.len().alias("n_min"))
         .sort("h"))
    del d
    n_raw = h.height
    h = h.filter(~pl.col("h").is_in((bad_hours * C.H1).tolist()))
    h = h.rename({"h": "ts"}).with_columns(pl.col("n_min").cast(pl.Int16))
    h.write_parquet(C.guard(C.BN / f"{sym}.parquet"), compression="zstd", compression_level=10)
    # 4h OI at 4h closes
    m = load_metrics(sym)
    oi_rows = 0
    if m.height:
        m = m.select("known_ts", "sum_open_interest").drop_nulls().filter(pl.col("sum_open_interest") > 0).sort("known_ts")
        if m.height and h.height:
            t0 = int(h["ts"][0]) // C.H4 * C.H4 + C.H4
            t1 = int(h["ts"][-1]) + C.H1
            closes = np.arange(t0, t1 + 1, C.H4, dtype=np.int64)
            kt = m["known_ts"].to_numpy()
            j = np.searchsorted(kt, closes, side="right") - 1
            ok = j >= 0
            oi = np.where(ok, m["sum_open_interest"].to_numpy().astype(float)[np.clip(j, 0, None)], np.nan)
            age = np.where(ok, closes - kt[np.clip(j, 0, None)], np.nan)
            o = pl.DataFrame({"close_ms": closes, "oi": oi, "oi_age_ms": age}).filter(pl.col("oi").is_not_nan())
            oi_rows = o.height
            o.write_parquet(C.guard(C.BN / f"{sym}_oi4h.parquet"), compression="zstd")
    return {"symbol": sym, "rows_1m": int(cnt["rows"]), "filler_rows": int(cnt["filler_rows"]), "runs": int(cnt["runs"]),
            "dead_tail_rows": int(cnt["dead_tail_rows"]), "hours_raw": int(n_raw), "hours_kept": int(h.height),
            "hours_dropped": int(n_raw - h.height), "first": C.iso(h["ts"][0]) if h.height else None,
            "last": C.iso(h["ts"][-1]) if h.height else None, "oi4h_rows": int(oi_rows)}


def main(argv: list[str]) -> None:
    syms = symbols() if not argv else argv
    man = C.OUT / "bn_manifest.json"
    done = {r["symbol"]: r for r in (C.load("bn_manifest.json") if man.exists() else [])}
    t0 = time.time()
    for i, s in enumerate(syms):
        if s in done and (C.BN / f"{s}.parquet").exists():
            continue
        done[s] = build_symbol(s)
        C.save("bn_manifest.json", sorted(done.values(), key=lambda r: r["symbol"]))
        C.log(i + 1, len(syms), s, done[s].get("hours_kept"), f"{time.time() - t0:.0f}s")
    C.log("done", len(done))


if __name__ == "__main__":
    main(sys.argv[1:])
