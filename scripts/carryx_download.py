"""CARRYX data (user-approved 2026-12-26): Bybit inverse quarterly futures BTC/ETH (1h, 2021-2026) for basis carry, and
Bybit spot 1h for the wide ALTWK universe (perps that also list on Bybit spot) from 2024-12-01 for the hedged-alt test.

Public v5 market endpoints only, no keys, <= 5 req/s (ai_trader.research.carry.data pacer). Writes only under
data/research/carryx/ (git-ignored; never the lake, never data/research/options*). Resumable: a file is skipped if it
already covers its window. Budget: stops if data/research/carryx exceeds 0.5 GB or free disk < 20 GB.

    python scripts/carryx_download.py futures
    python scripts/carryx_download.py spot
"""

from __future__ import annotations

import shutil
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from ai_trader.research.carry.data import FORBIDDEN, H_MS, _get, klines

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "carryx"
MONTHS = {"H": 3, "M": 6, "U": 9, "Z": 12}
SPOT_FROM = datetime(2024, 12, 1, tzinfo=UTC)


def _budget() -> None:
    used = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e9 if OUT.exists() else 0.0
    free = shutil.disk_usage(ROOT).free / 1e9
    if used > 0.5 or free < 20:
        raise SystemExit(f"budget stop: dataset {used:.2f} GB, free disk {free:.1f} GB")


def last_friday(y: int, m: int) -> date:
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - 4) % 7)


def futures() -> None:
    now_ms = int(datetime.now(UTC).timestamp() * 1000) // H_MS * H_MS
    (OUT / "futures_1h").mkdir(parents=True, exist_ok=True)
    for base in ("BTC", "ETH"):
        for y in range(2021, 2028):
            for code, m in MONTHS.items():
                exp = datetime.combine(last_friday(y, m), datetime.min.time(), UTC) + timedelta(hours=8)
                if exp < datetime(2021, 3, 1, tzinfo=UTC) or exp > datetime(2027, 12, 31, tzinfo=UTC):
                    continue
                sym = f"{base}USD{code}{y % 100:02d}"
                p = OUT / "futures_1h" / f"{sym}.parquet"
                start = int((exp - timedelta(days=200)).timestamp() * 1000)
                end = min(int((exp + timedelta(days=1)).timestamp() * 1000), now_ms)
                if p.is_file():
                    print(f"{sym}: cached")
                    continue
                if start >= now_ms:
                    continue
                _budget()
                try:
                    d = klines("inverse", sym, start, end)
                except RuntimeError as e:
                    if "Symbol Is Invalid" in str(e):
                        print(f"{sym}: not listed on Bybit (skipped)")
                        continue
                    raise
                d = d.with_columns(pl.lit(sym).alias("symbol"), pl.lit(int(exp.timestamp() * 1000)).alias("expiry_ms"))
                if d.height:
                    d.write_parquet(p, compression="zstd")
                print(f"{sym}: {d.height} bars (expiry {exp:%Y-%m-%d})")


def spot() -> None:
    perps = sorted(f.stem for f in (ROOT / "data" / "research" / "altwk" / "raw" / "funding").glob("*.parquet"))
    spot_syms = {x["symbol"] for x in _get("/v5/market/instruments-info", {"category": "spot", "limit": 1000}).get("list", [])}
    done23 = {f.stem for f in (ROOT / "data" / "research" / "carry" / "raw" / "spot_1h").glob("*.parquet")}
    syms = [s for s in perps if s in spot_syms and s not in FORBIDDEN and s not in done23]
    print(f"ALTWK perps {len(perps)}, on Bybit spot now {sum(s in spot_syms for s in perps)}, new (excluding the 23 cached) {len(syms)}")
    (OUT / "spot_1h").mkdir(parents=True, exist_ok=True)
    end = int(datetime.now(UTC).timestamp() * 1000) // H_MS * H_MS
    for i, s in enumerate(syms):
        p = OUT / "spot_1h" / f"{s}.parquet"
        if p.is_file():
            continue
        _budget()
        try:
            d = klines("spot", s, int(SPOT_FROM.timestamp() * 1000), end)
        except RuntimeError as e:
            print(f"[{i + 1}/{len(syms)}] {s}: skipped ({str(e)[-60:]})")
            continue
        if d.height:
            d.write_parquet(p, compression="zstd")
        print(f"[{i + 1}/{len(syms)}] {s}: {d.height} bars")


if __name__ == "__main__":
    {"futures": futures, "spot": spot}[sys.argv[1]]()
