"""COMPB public data download (tiny; data/raw/ext/compb, git-ignored). No statistics here.

* Upbit public REST daily candles KRW-BTC, KRW-ETH (candle_date_time_utc, 00:00-24:00 UTC), 200 rows per request, paced
  at 1 request / 0.3 s (well inside Upbit's public quota). https://api.upbit.com/v1/candles/days
* Coinbase Exchange public REST daily candles BTC-USD, ETH-USD (granularity 86400, UTC days), 300 rows per request.
  https://api.exchange.coinbase.com/products/<p>/candles
* yfinance KRW=X daily (USD/KRW).

    python -m ai_trader.research.compb.download
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "raw" / "ext" / "compb"
UA = {"User-Agent": "AI_Trader research (personal, low-rate)"}


def upbit(market: str, start: str = "2017-09-25") -> pd.DataFrame:
    rows, to = [], None
    stop = pd.Timestamp(start, tz="UTC")
    for _ in range(200):
        p = {"market": market, "count": 200}
        if to:
            p["to"] = to
        r = requests.get("https://api.upbit.com/v1/candles/days", params=p, headers=UA, timeout=30)
        r.raise_for_status()
        js = r.json()
        if not js:
            break
        rows += js
        first = pd.Timestamp(js[-1]["candle_date_time_utc"], tz="UTC")
        if first <= stop:
            break
        to = first.strftime("%Y-%m-%dT%H:%M:%SZ")
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df["candle_date_time_utc"], utc=True).dt.normalize()
    df = df.rename(columns={"opening_price": "open", "high_price": "high", "low_price": "low", "trade_price": "close",
                            "candle_acc_trade_price": "quote_volume"})
    return df[["day", "open", "high", "low", "close", "quote_volume"]].drop_duplicates("day").sort_values("day").reset_index(drop=True)


def coinbase(product: str, start: str = "2016-01-01") -> pd.DataFrame:
    rows = []
    t0 = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(datetime.now(UTC)).normalize()
    while t0 < end:
        t1 = min(t0 + timedelta(days=299), end)
        r = requests.get(f"https://api.exchange.coinbase.com/products/{product}/candles",
                         params={"granularity": 86400, "start": t0.isoformat(), "end": t1.isoformat()}, headers=UA, timeout=30)
        r.raise_for_status()
        rows += r.json()
        t0 = t1 + timedelta(days=1)
        time.sleep(0.4)
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
    df["day"] = pd.to_datetime(df["t"], unit="s", utc=True)
    return df[["day", "open", "high", "low", "close", "volume"]].drop_duplicates("day").sort_values("day").reset_index(drop=True)


def binance_spot(sym: str) -> pd.DataFrame:
    """Binance spot daily klines (public REST api/v3/klines, 1000 rows per request)."""
    rows, start = [], int(pd.Timestamp("2017-08-01", tz="UTC").timestamp() * 1000)
    while True:
        r = requests.get("https://api.binance.com/api/v3/klines", params={"symbol": sym, "interval": "1d", "startTime": start,
                                                                          "limit": 1000}, headers=UA, timeout=30)
        r.raise_for_status()
        js = r.json()
        if not js:
            break
        rows += js
        start = js[-1][0] + 86_400_000
        if len(js) < 1000:
            break
        time.sleep(0.5)
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["t", "open", "high", "low", "close", "volume"]
    df["day"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    return df[["day", "open", "high", "low", "close", "volume"]]


def krw() -> pd.DataFrame:
    import yfinance as yf

    d = yf.download("KRW=X", start="2017-01-01", interval="1d", progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]
    d = d.reset_index()
    d = d.rename(columns={d.columns[0]: "day"})
    d["day"] = pd.to_datetime(d["day"], utc=True).dt.normalize()
    d.columns = [str(c).lower() for c in d.columns]
    return d[["day", "close"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    jobs = {"upbit_KRW-BTC": lambda: upbit("KRW-BTC"), "upbit_KRW-ETH": lambda: upbit("KRW-ETH"),
            "coinbase_BTC-USD": lambda: coinbase("BTC-USD"), "coinbase_ETH-USD": lambda: coinbase("ETH-USD"), "yf_KRW=X": krw,
            "binance_spot_BTCUSDT": lambda: binance_spot("BTCUSDT"), "binance_spot_ETHUSDT": lambda: binance_spot("ETHUSDT")}
    for name, fnc in jobs.items():
        df = fnc()
        f = OUT / f"{name.replace('=', '_')}.parquet"
        df.to_parquet(f, index=False)
        man[name] = {"rows": int(len(df)), "first": str(df["day"].min()), "last": str(df["day"].max()), "bytes": f.stat().st_size,
                     "fetched": datetime.now(UTC).isoformat()}
        print(name, man[name], flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
