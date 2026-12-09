"""External series PAIRSTRESS needs that the lake / pairs raw cache do not hold (public endpoints only, cached once):

* Bybit spot USDCUSDT (daily 2022-06 ->, hourly 2023-03-08..03-20 and 2025-12-15 ->): stablecoin basis and the 2023 depeg.
* yfinance GC=F (gold futures, daily 2000 ->): 5 %+ gold days and weekend gaps.
* yfinance IBIT (daily 2024-01-11 ->): US-open gaps of the cash ETF.
Nothing here touches .env, keys or the lake.
"""
from __future__ import annotations

import json
import time
import urllib.request

import pandas as pd

from ai_trader.research.spreads2 import core as C

RAW = C.ROOT / "data" / "research" / "pairstress" / "raw"
BYBIT = "https://api.bybit.com/v5/market/kline?category=spot&symbol={s}&interval={i}&start={a}&end={b}&limit=1000"


def _ms(ts: str) -> int:
    return int(pd.Timestamp(ts, tz="UTC").value // 1_000_000)


def bybit_spot(sym: str, interval: str, start: str, end: str) -> pd.DataFrame:
    step = {"D": 86_400_000, "60": 3_600_000}[interval] * 1000
    a, e, rows = _ms(start), _ms(end), []
    while a < e:
        b = min(a + step - 1, e)
        with urllib.request.urlopen(BYBIT.format(s=sym, i=interval, a=a, b=b), timeout=30) as r:
            js = json.loads(r.read())
        rows += js["result"]["list"]
        a = b + 1
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume", "turnover"]).astype(float)
    df["ts"] = pd.to_datetime(df.ms.astype("int64"), unit="ms", utc=True)
    return df.drop_duplicates("ts").set_index("ts").sort_index()[["open", "high", "low", "close"]]


def _yf(tk: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    d = yf.download(tk, start=start, progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d.index = pd.DatetimeIndex(d.index).tz_localize("UTC")
    return d[["Open", "High", "Low", "Close"]].rename(columns=str.lower)


def fetch_all() -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = {
        "usdc_1d": lambda: bybit_spot("USDCUSDT", "D", "2022-06-01", "2026-12-09"),
        "usdc_1h_2023": lambda: bybit_spot("USDCUSDT", "60", "2023-03-08", "2023-03-20"),
        "usdc_1h": lambda: bybit_spot("USDCUSDT", "60", "2025-12-15", "2026-12-09"),
        "gold_1d": lambda: _yf("GC=F", "2000-01-01"),
        "ibit_1d": lambda: _yf("IBIT", "2024-01-11"),
    }
    out = {}
    for k, fn in jobs.items():
        f = RAW / f"{k}.parquet"
        if not f.is_file():
            fn().to_parquet(f)
        out[k] = len(pd.read_parquet(f))
    return out


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / f"{name}.parquet")


if __name__ == "__main__":
    print(fetch_all())
