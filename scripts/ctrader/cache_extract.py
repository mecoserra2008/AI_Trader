"""Extract cTrader's local backtesting cache (BlackBull) into parquet. READ-ONLY on the cache; no server calls.

cTrader keeps every tick / bar series it has downloaded for a backtest under
  %APPDATA%/Spotware/Cache/<broker>/BacktestingCache/V1/<account>/<SYMBOL>/<tf>/<file>
  t1/<yyyymmdd>.zticks   gzip, 24-byte records: int64 time_ms (UTC), int64 bid*1e5, int64 ask*1e5
  <tf>/<date>.zbars      gzip, 48-byte records: int64 time_ms (UTC, bar open), int64 open/high/low/close*1e5 (bid),
                         int64 tick volume
Files ending in .tmp are partial downloads and are skipped. The same day can exist under several accounts (demo / live
servers); ticks are merged per symbol and de-duplicated on (time_ms, bid, ask), bars on time_ms (the account with more
records for that file wins).

Output: data/raw/blackbull_cache/<SYMBOL>/t1.parquet (time_utc, bid, ask) and <SYMBOL>/<tf>.parquet
(time_utc, open, high, low, close, tick_volume) + manifest.json with per-series day coverage and gaps.
Usage: python scripts/ctrader/cache_extract.py [--broker blackbullmarkets] [--symbols NAS100 XAUUSD ...]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "blackbull_cache"
SCALE = 1e5


def cache_root(broker: str) -> Path:
    return Path(os.environ["APPDATA"]) / "Spotware" / "Cache" / broker / "BacktestingCache" / "V1"


def read_records(path: Path, width: int) -> np.ndarray:
    raw = path.read_bytes()
    data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    n = len(data) // width
    if n * width != len(data):
        raise ValueError(f"{path}: {len(data)} bytes is not a multiple of {width}")
    return np.frombuffer(data, dtype="<i8").reshape(n, width // 8)


def extract_symbol(root: Path, symbol: str) -> dict:
    files: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))  # tf -> file name -> paths
    for acct in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "InUseMarkers"):
        sdir = acct / symbol
        if not sdir.is_dir():
            continue
        for tfdir in sdir.iterdir():
            for f in tfdir.iterdir():
                if f.suffix in (".zticks", ".zbars"):
                    files[tfdir.name][f.name].append(f)
    out_dir = OUT / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for tf, by_name in sorted(files.items()):
        ticks = tf == "t1"
        width = 24 if ticks else 48
        target = out_dir / f"{tf}.parquet"
        writer, rows, first, last, day_set, parts = None, 0, None, None, set(), []
        for name, paths in sorted(by_name.items()):   # file names sort in time order (yyyymmdd...)
            arrs = []
            for p in paths:
                try:
                    arrs.append(read_records(p, width))
                except (OSError, ValueError, EOFError) as e:
                    print(f"skip {p}: {e}")
            if not arrs:
                continue
            if not ticks:
                parts.append(max(arrs, key=len))
                continue
            # ticks: one file = one UTC day; de-duplicate across accounts and stream it out (memory = one day)
            a = np.unique(np.concatenate(arrs), axis=0)
            if not len(a):
                continue
            t = pa.table({"time_utc": pa.array(a[:, 0], pa.timestamp("ms", tz="UTC")),
                          "bid": a[:, 1] / SCALE, "ask": a[:, 2] / SCALE})
            if writer is None:
                writer = pq.ParquetWriter(target, t.schema, compression="zstd")
            writer.write_table(t)
            rows += len(a)
            first = a[0, 0] if first is None else first
            last = a[-1, 0]
            day_set.update(np.unique(a[:, 0] // 86_400_000).tolist())
        if writer is not None:
            writer.close()
        if not ticks:
            if not parts:
                continue
            a = np.concatenate(parts)
            del parts
            a = a[np.argsort(a[:, 0], kind="stable")]
            a = a[np.r_[True, np.diff(a[:, 0]) != 0]]
            pd.DataFrame({"time_utc": pd.to_datetime(a[:, 0], unit="ms", utc=True),
                          "open": a[:, 1] / SCALE, "high": a[:, 2] / SCALE, "low": a[:, 3] / SCALE,
                          "close": a[:, 4] / SCALE, "tick_volume": a[:, 5]}).to_parquet(target, index=False)
            rows, first, last = len(a), a[0, 0], a[-1, 0]
            day_set = set(np.unique(a[:, 0] // 86_400_000).tolist())
        if not rows:
            continue
        days = pd.DatetimeIndex(pd.to_datetime(sorted(day_set), unit="D"))
        wk = pd.date_range(days.min(), days.max(), freq="D")
        wk = wk[wk.day_of_week < 5]
        missing = wk.difference(days)
        info[tf] = {"rows": int(rows), "first": str(pd.Timestamp(first, unit="ms")),
                    "last": str(pd.Timestamp(last, unit="ms")),
                    "days": int(len(days)), "weekdays_missing": int(len(missing)), "gaps": _runs(missing)}
        print(f"{symbol} {tf}: {rows:,} rows {info[tf]['first'][:10]}..{info[tf]['last'][:10]} "
              f"days {len(days)} weekdays missing {len(missing)}")
    return info


def _runs(missing: pd.DatetimeIndex) -> list[str]:
    """Missing weekdays collapsed into ranges (a weekend inside a range does not break it)."""
    runs, start, prev = [], None, None
    for d in missing:
        if start is None:
            start = prev = d
        elif (d - prev).days <= 3:
            prev = d
        else:
            runs.append(f"{start.date()}..{prev.date()}")
            start = prev = d
    if start is not None:
        runs.append(f"{start.date()}..{prev.date()}")
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", default="blackbullmarkets")
    ap.add_argument("--symbols", nargs="*", default=None, help="default: every symbol in the cache")
    a = ap.parse_args()
    root = cache_root(a.broker)
    syms = a.symbols or sorted({s.name for acct in root.iterdir() if acct.is_dir() and acct.name != "InUseMarkers"
                                for s in acct.iterdir() if s.is_dir()})
    manifest = {s: extract_symbol(root, s) for s in syms}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
