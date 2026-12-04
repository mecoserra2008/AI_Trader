"""PX data: Bybit PUBLIC v5 linear klines (5m, 1m) and funding history for the PX pairs study (2026-12-04).

    uv run python -m ai_trader.research.px_data fetch      # 5m tails + new symbols, 1m from 2026-10-30, funding

Public endpoints only, no keys. Files under data/research/px/ (zstd parquet). The 23 universe-L symbols reuse the BOS
5m cache (data/research/bos/bars/5m/<SYM>_2026.parquet, complete to 2026-11-15 17:55) and only fetch the tail.
Point in time: a 5m bar is identified by its open time (event_ts); it is known at event_ts + 5 min.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "px"
BOS = ROOT / "data" / "research" / "bos" / "bars" / "5m"
BASE = "https://api.bybit.com"
UA = {"User-Agent": "AI_Trader-research/0.1 (public market data)"}

# Tier A/B crypto perps of config/settings.yaml flow.streams (innovation-zone tokens LIT/BEAM/PUMPFUN, XAUT, TradFi and
# SPYUSDT excluded).
UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "1000PEPEUSDT", "ENAUSDT", "DOGEUSDT",
            "SUIUSDT", "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "ADAUSDT", "AVAXUSDT",
            "LTCUSDT", "BCHUSDT", "DOTUSDT", "TRXUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "XLMUSDT", "ZECUSDT", "XMRUSDT",
            "ONDOUSDT", "INJUSDT", "ARBUSDT", "TAOUSDT", "ZROUSDT"]
START_5M = pd.Timestamp("2026-01-01", tz="UTC")
START_1M = pd.Timestamp("2026-10-30", tz="UTC")
END = pd.Timestamp("2026-12-04 22:00", tz="UTC")   # data cut for the historical study; later bars are forward
_last = [0.0]


def _get(path: str, params: dict) -> dict:
    gap = 0.12 - (time.time() - _last[0])
    if gap > 0:
        time.sleep(gap)
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    for k in range(5):
        try:
            _last[0] = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                js = json.loads(r.read().decode())
            if js.get("retCode") == 0:
                return js["result"]
            if js.get("retCode") == 10006:   # rate limit
                time.sleep(2 + 2 * k)
                continue
            raise RuntimeError(f"{url}: {js.get('retCode')} {js.get('retMsg')}")
        except (OSError, ValueError):
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"failed {url}")


def klines(sym: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Bars with open time in [start, end). Bybit returns newest first, at most 1000 per call."""
    step = pd.Timedelta(minutes=int(interval))
    rows: list[list] = []
    cur = start
    while cur < end:
        stop = min(cur + step * 1000, end) - pd.Timedelta(milliseconds=1)
        res = _get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": interval,
                                         "start": int(cur.timestamp() * 1000), "end": int(stop.timestamp() * 1000),
                                         "limit": 1000})
        rows += res.get("list", [])
        cur = cur + step * 1000
    if not rows:
        return pd.DataFrame(columns=["event_ts", "open", "high", "low", "close", "volume", "turnover"])
    d = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume", "turnover"])
    d["event_ts"] = pd.to_datetime(d.pop("t").astype("int64"), unit="ms", utc=True)
    d = d.astype({c: "float64" for c in ["open", "high", "low", "close", "volume", "turnover"]})
    d = d.drop_duplicates("event_ts").sort_values("event_ts")
    d = d[(d.event_ts >= start) & (d.event_ts < end)]
    return d[["event_ts", "open", "high", "low", "close", "volume", "turnover"]].reset_index(drop=True)


def funding(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows: list[dict] = []
    hi = end
    while True:
        res = _get("/v5/market/funding/history", {"category": "linear", "symbol": sym, "startTime": int(start.timestamp() * 1000),
                                                  "endTime": int(hi.timestamp() * 1000), "limit": 200})
        lst = res.get("list", [])
        rows += lst
        if len(lst) < 200:
            break
        hi = pd.to_datetime(int(lst[-1]["fundingRateTimestamp"]) - 1, unit="ms", utc=True)
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=["ts", "rate"])
    d = pd.DataFrame({"ts": pd.to_datetime(d.fundingRateTimestamp.astype("int64"), unit="ms", utc=True),
                      "rate": d.fundingRate.astype(float)})
    return d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def fetch() -> None:
    for sub in ("bars5m", "bars1m", "funding"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    man: dict = {"source": BASE, "category": "linear", "end": str(END), "files": {}}
    for sym in UNIVERSE:
        cache = BOS / f"{sym}_2026.parquet"
        if cache.is_file():
            c = pd.read_parquet(cache)
            st = c.event_ts.max() + pd.Timedelta(minutes=5)
        else:
            st = START_5M
        d5 = klines(sym, "5", st, END)
        d5.to_parquet(OUT / "bars5m" / f"{sym}.parquet", compression="zstd")
        d1 = klines(sym, "1", START_1M, END)
        d1.to_parquet(OUT / "bars1m" / f"{sym}.parquet", compression="zstd")
        f = funding(sym, START_5M - pd.Timedelta(days=1), END)
        f.to_parquet(OUT / "funding" / f"{sym}.parquet", compression="zstd")
        man["files"][sym] = {"5m_from": str(st), "5m_rows": len(d5), "1m_rows": len(d1), "funding_rows": len(f),
                             "cache_used": cache.is_file()}
        print(sym, man["files"][sym], flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def bars5m(sym: str) -> pd.DataFrame:
    parts = []
    cache = BOS / f"{sym}_2026.parquet"
    if cache.is_file():
        parts.append(pd.read_parquet(cache))
    parts.append(pd.read_parquet(OUT / "bars5m" / f"{sym}.parquet"))
    d = pd.concat(parts).drop_duplicates("event_ts").sort_values("event_ts")
    return d[d.event_ts < END].set_index("event_ts")


def bars1m(sym: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / "bars1m" / f"{sym}.parquet").set_index("event_ts")


def funding_rates(sym: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / "funding" / f"{sym}.parquet")


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
