"""EQ: public Bybit klines for the stock / ETF perps (no keys). Resumable: files already on disk are skipped.

    .venv/Scripts/python.exe scripts/eq_klines.py session --days 2026-11-25 2026-11-30 [--symbols ...]
        1 m last-price kline + 1 m index-price kline over 12:00-22:00 UTC of each day
        -> data/research/eq/klines/1m/<day>/<SYM>.parquet (t, o, h, l, c, v, turnover, ic = index close)
    .venv/Scripts/python.exe scripts/eq_klines.py hourly [--symbols ...]
        1 h last-price kline from launch to now -> data/research/eq/klines/1h/<SYM>.parquet

Universe: US-region stock / ETF rows of the 11-29 snapshot unless --symbols is given. SPY symbols are refused.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "research" / "eq" / "klines"
UNIV = ROOT / "data" / "research" / "bybit_universe" / "instruments_20261129.csv"
INFO = ROOT / "data" / "research" / "eq" / "instruments_info.csv"
BASE = "https://api.bybit.com"


def get(path: str, **params) -> list:
    url = f"{BASE}{path}?" + "&".join(f"{k}={v}" for k, v in params.items())
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eq-research"}), timeout=20) as r:
                d = json.loads(r.read().decode())
            if d.get("retCode") == 0:
                time.sleep(0.05)
                return d["result"].get("list") or []
            time.sleep(2 + 2 * attempt)
        except Exception:  # noqa: BLE001
            time.sleep(1 + attempt)
    raise RuntimeError(f"failed: {url}")


def us_symbols() -> list[str]:
    rows = list(csv.DictReader(UNIV.open(encoding="utf-8")))
    return [r["symbol"] for r in rows if r["type"] in ("stock", "ETF") and r["region"] == "US" and "SPY" not in r["symbol"]]


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def atomic(df: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(dest)


def session(days: list[str], syms: list[str]) -> None:
    for d in days:
        d0 = datetime.fromisoformat(d).replace(tzinfo=UTC)
        a, b = ms(d0 + timedelta(hours=12)), ms(d0 + timedelta(hours=22)) - 60_000
        for s in syms:
            dest = OUT / "1m" / d / f"{s}.parquet"
            if dest.exists():
                continue
            k = get("/v5/market/kline", category="linear", symbol=s, interval=1, start=a, end=b, limit=1000)
            ix = get("/v5/market/index-price-kline", category="linear", symbol=s, interval=1, start=a, end=b, limit=1000)
            if not k and not ix:
                atomic(pd.DataFrame({"t": pd.Series(dtype="int64")}), dest)
                continue
            kd = pd.DataFrame(k, columns=["t", "o", "h", "l", "c", "v", "turnover"]).astype(float) if k else pd.DataFrame(
                columns=["t", "o", "h", "l", "c", "v", "turnover"])
            idf = pd.DataFrame(ix, columns=["t", "io", "ih", "il", "ic"]).astype(float)[["t", "ic"]] if ix else pd.DataFrame(columns=["t", "ic"])
            df = kd.merge(idf, on="t", how="outer").sort_values("t")
            df["t"] = df["t"].astype("int64")
            atomic(df, dest)
        print(f"session {d}: done", flush=True)


def hourly(syms: list[str]) -> None:
    info = {r["symbol"]: r for r in csv.DictReader(INFO.open(encoding="utf-8"))}
    now = ms(datetime.now(UTC))
    for s in syms:
        dest = OUT / "1h" / f"{s}.parquet"
        if dest.exists():
            continue
        start = int(info[s]["launch_ms"]) if s in info else ms(datetime(2026, 4, 1, tzinfo=UTC))
        rows, a = [], start
        while a < now:
            b = min(a + 999 * 3_600_000, now)
            rows += get("/v5/market/kline", category="linear", symbol=s, interval=60, start=a, end=b, limit=1000)
            a = b + 3_600_000
        df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "turnover"]).astype(float).drop_duplicates("t").sort_values("t")
        df["t"] = df["t"].astype("int64")
        atomic(df, dest)
        print(f"hourly {s}: {len(df)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["session", "hourly"])
    ap.add_argument("--days", nargs="*", default=[])
    ap.add_argument("--symbols", nargs="*", default=None)
    a = ap.parse_args()
    syms = [s for s in (a.symbols or us_symbols()) if "SPY" not in s.upper()]
    if a.mode == "session":
        session(a.days, syms)
    else:
        hourly(syms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
