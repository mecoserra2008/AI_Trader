"""FPT 1m backfill (user-approved 2026-12-06 ~11:45 UTC): Bybit PUBLIC v5 linear 1m klines for the 23 FPT tokens from the
first available day to 2026-06-30 23:59 UTC (llm_in_sample only).

    python scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name fpt -- \
        uv run python -m ai_trader.research.fpt.kline1m fetch        # resumable: finished months are skipped
    uv run python -m ai_trader.research.fpt.kline1m status

Public endpoint only (no keys, no orders), paced at <= 5 requests / s (the IP is shared with the desk and IX; the cap asked
for is 6). June 2026 is copied from the IX 1m files (data/research/ix/raw/k1m, filtered to event_ts < 2026-07-01), not
re-downloaded. Files: data/research/fpt/1m/<SYM>/<YYYY-MM>.parquet (zstd), columns event_ts (bar open, UTC), open, high, low,
close, volume, turnover. A bar is known at event_ts + 1 min. SPYUSDT is never requested.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import polars as pl

from ai_trader.research.fpt import common as C

END = pd.Timestamp("2026-07-01", tz="UTC")
JUNE = pd.Timestamp("2026-06-01", tz="UTC")
FLOOR = pd.Timestamp("2020-01-01", tz="UTC")


def symbols() -> list[str]:
    P = C.load_panel_is(("ts", "symbols"))
    return [str(s) for s in P["symbols"] if str(s) not in C.EXCLUDED]


def out_dir(sym: str) -> Path:
    p = C.sub("1m") / sym
    p.mkdir(parents=True, exist_ok=True)
    return p


def _ix():
    from ai_trader.research.ix import data as ixd

    ixd.MIN_GAP = 0.2  # <= 5 requests / s for this process
    return ixd


def first_day(sym: str) -> pd.Timestamp:
    meta = C.sub("1m") / "first_day.json"
    js = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    if sym in js:
        return pd.Timestamp(js[sym])
    d = _ix().klines(sym, "D", FLOOR, END)
    fd = d["event_ts"].min() if len(d) else JUNE
    js[sym] = str(fd)
    meta.write_text(json.dumps(js, indent=1), encoding="utf-8", newline="\n")
    return fd


def fetch(only: list[str] | None = None) -> None:
    ixd = _ix()
    for sym in symbols():
        if only and sym not in only:
            continue
        fd = first_day(sym)
        months = pd.date_range(fd.to_period("M").to_timestamp().tz_localize("UTC"), END - pd.Timedelta(days=1), freq="MS")
        t0, n_new = time.time(), 0
        for m in months:
            p = out_dir(sym) / f"{m:%Y-%m}.parquet"
            if p.is_file():
                continue
            lo, hi = max(m, fd), min(m + pd.offsets.MonthBegin(1), END)
            if m >= JUNE:
                ixf = C.root().parent / "ix" / "raw" / "k1m" / f"{sym}.parquet"
                cut = pl.lit(C.KNOWLEDGE_CUTOFF).cast(pl.Datetime("us", "UTC"))
                df = pl.scan_parquet(ixf).filter(pl.col("event_ts") < cut).collect().to_pandas()
            else:
                df = ixd.klines(sym, "1", lo, hi)
            tmp = p.with_suffix(".tmp")
            pl.from_pandas(df).write_parquet(tmp, compression="zstd", compression_level=9)
            tmp.replace(p)
            n_new += 1
        print(sym, "months new", n_new, "of", len(months), f"{time.time() - t0:.0f}s", flush=True)


def load(sym: str, start=None, end=None) -> pl.DataFrame:
    fs = sorted(out_dir(sym).glob("*.parquet"))
    if not fs:
        return pl.DataFrame()
    lf = pl.scan_parquet(fs)
    if start is not None:
        lf = lf.filter(pl.col("event_ts") >= pl.lit(start).cast(pl.Datetime("us", "UTC")))
    if end is not None:
        lf = lf.filter(pl.col("event_ts") < pl.lit(end).cast(pl.Datetime("us", "UTC")))
    df = lf.with_columns(pl.col("event_ts").cast(pl.Datetime("us", "UTC"))).collect()
    return df.unique("event_ts", keep="last").sort("event_ts")


def status() -> None:
    tot = 0
    for sym in symbols():
        fs = sorted(out_dir(sym).glob("*.parquet"))
        sz = sum(f.stat().st_size for f in fs)
        tot += sz
        print(sym, len(fs), "months", f"{sz / 1e6:.0f} MB", fs[0].stem if fs else "", fs[-1].stem if fs else "")
    print("total", f"{tot / 1e9:.2f} GB")


if __name__ == "__main__":
    cmd = sys.argv[1:2]
    if cmd == ["fetch"]:
        fetch(sys.argv[2:] or None)
    elif cmd == ["status"]:
        status()
