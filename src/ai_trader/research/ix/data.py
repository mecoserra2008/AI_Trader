"""IX data: Bybit PUBLIC v5 linear 1m / 1d klines, funding and open-interest history, instrument launch times.

    uv run python -m ai_trader.research.ix.data fetch      # resumable: a symbol whose files exist is skipped
    uv run python -m ai_trader.research.ix.data status

Public endpoints only, no keys, no orders. Rate limited to <= 6.5 requests / s (other desk processes share the IP).
Universe: data/mm/universe.json snapshot (2026-12-05 16:23 UTC, 200 perps) minus SPYUSDT (never touched) and minus the
gold tokens XAUTUSDT / PAXGUSDT (not crypto risk; excluded from every cross-section). Survivorship: today's list.
Files (zstd parquet) under data/research/ix/raw/{k1m,k1d,funding,oi}/<SYM>.parquet. A kline is identified by its open
time `event_ts`; it is known at event_ts + interval. Data cut END: later bars belong to the forward period.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "ix"
RAW = OUT / "raw"
BASE = "https://api.bybit.com"
UA = {"User-Agent": "AI_Trader-research/0.1 (public market data)"}
START_1M = pd.Timestamp("2026-06-01", tz="UTC")
START_D = pd.Timestamp("2023-01-01", tz="UTC")
END = pd.Timestamp("2026-12-05 17:00", tz="UTC")
EXCLUDE = {"SPYUSDT", "XAUTUSDT", "PAXGUSDT"}
MIN_GAP = 0.155
_last = [0.0]
_lock = threading.Lock()
WORKERS = 2


def universe() -> list[str]:
    js = json.loads((ROOT / "data" / "mm" / "universe.json").read_text(encoding="utf-8"))
    return [u["symbol"] for u in js["universe"] if u["symbol"] not in EXCLUDE]


def _get(path: str, params: dict) -> dict:
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    for k in range(8):
        with _lock:   # global pacing across worker threads: <= 1 / MIN_GAP requests per second
            gap = MIN_GAP - (time.time() - _last[0])
            if gap > 0:
                time.sleep(gap)
            _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
                js = json.loads(r.read().decode())
            if js.get("retCode") == 0:
                return js["result"]
            if js.get("retCode") in (10006, 10016):   # rate limit / transient service error
                time.sleep(3 + 3 * k)
                continue
            raise RuntimeError(f"{path} {params.get('symbol')}: {js.get('retCode')} {js.get('retMsg')}")
        except (OSError, ValueError):
            time.sleep(2 + 2 * k)
    raise RuntimeError(f"failed {url}")


def klines(sym: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Bars with open time in [start, end). Newest first from Bybit, <= 1000 per call."""
    step = pd.Timedelta(minutes=int(interval)) if interval.isdigit() else pd.Timedelta(days=1)
    parts: list[np.ndarray] = []
    cur = start
    while cur < end:
        stop = min(cur + step * 1000, end) - pd.Timedelta(milliseconds=1)
        res = _get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": interval,
                                         "start": int(cur.timestamp() * 1000), "end": int(stop.timestamp() * 1000),
                                         "limit": 1000})
        lst = res.get("list", [])
        if lst:
            parts.append(np.asarray(lst, dtype="float64"))
        cur = cur + step * 1000
    cols = ["t", "open", "high", "low", "close", "volume", "turnover"]
    if not parts:
        return pd.DataFrame(columns=["event_ts"] + cols[1:])
    d = pd.DataFrame(np.vstack(parts), columns=cols)
    d["event_ts"] = pd.to_datetime(d.pop("t").astype("int64"), unit="ms", utc=True)
    d = d.drop_duplicates("event_ts").sort_values("event_ts")
    d = d[(d.event_ts >= start) & (d.event_ts < end)]
    out = d[["event_ts"] + cols[1:]].reset_index(drop=True)
    for c in cols[1:]:
        out[c] = out[c].astype("float32") if c in ("volume",) else out[c]
    return out


def funding(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows: list[dict] = []
    hi = end
    while True:
        res = _get("/v5/market/funding/history", {"category": "linear", "symbol": sym,
                                                  "startTime": int(start.timestamp() * 1000),
                                                  "endTime": int(hi.timestamp() * 1000), "limit": 200})
        lst = res.get("list", [])
        rows += lst
        if len(lst) < 200:
            break
        hi = pd.to_datetime(int(lst[-1]["fundingRateTimestamp"]) - 1, unit="ms", utc=True)
    if not rows:
        return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), "rate": pd.Series(dtype="float64")})
    d = pd.DataFrame(rows)
    d = pd.DataFrame({"ts": pd.to_datetime(d.fundingRateTimestamp.astype("int64"), unit="ms", utc=True),
                      "rate": d.fundingRate.astype(float)})
    return d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def open_interest(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """4h open interest (contracts), newest first with a cursor; ts = the snapshot time."""
    rows: list[dict] = []
    cursor = ""
    for _ in range(200):
        p = {"category": "linear", "symbol": sym, "intervalTime": "4h", "startTime": int(start.timestamp() * 1000),
             "endTime": int(end.timestamp() * 1000), "limit": 200}
        if cursor:
            p["cursor"] = cursor
        res = _get("/v5/market/open-interest", p)
        lst = res.get("list", [])
        rows += lst
        cursor = res.get("nextPageCursor", "")
        if not lst or not cursor:
            break
    if not rows:
        return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), "oi": pd.Series(dtype="float64")})
    d = pd.DataFrame(rows)
    d = pd.DataFrame({"ts": pd.to_datetime(d.timestamp.astype("int64"), unit="ms", utc=True),
                      "oi": d.openInterest.astype(float)})
    return d.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def instruments() -> dict:
    out: dict = {}
    cursor = ""
    for _ in range(20):
        p = {"category": "linear", "limit": 1000}
        if cursor:
            p["cursor"] = cursor
        res = _get("/v5/market/instruments-info", p)
        for it in res.get("list", []):
            out[it["symbol"]] = {"launchTime": int(it.get("launchTime", 0) or 0),
                                 "tickSize": it.get("priceFilter", {}).get("tickSize"),
                                 "minNotional": it.get("lotSizeFilter", {}).get("minNotionalValue"),
                                 "fundingInterval": it.get("fundingInterval"), "status": it.get("status")}
        cursor = res.get("nextPageCursor", "")
        if not cursor:
            break
    return out


def _save(d: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    d.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ip = OUT / "instruments.json"
    if not ip.is_file():
        ip.write_text(json.dumps(instruments(), indent=0), encoding="utf-8")
    log = OUT / "fetch_manifest.jsonl"
    syms = universe()
    wlock = threading.Lock()

    def one(n: int, sym: str) -> None:
        f1 = RAW / "k1m" / f"{sym}.parquet"
        if f1.is_file() and (RAW / "oi" / f"{sym}.parquet").is_file():
            return
        t0 = time.time()
        try:
            dd = klines(sym, "D", START_D, END.floor("D"))
            _save(dd, RAW / "k1d" / f"{sym}.parquet")
            fu = funding(sym, START_1M - pd.Timedelta(days=45), END)
            _save(fu, RAW / "funding" / f"{sym}.parquet")
            d1 = klines(sym, "1", START_1M, END)
            _save(d1, f1)
            oi = open_interest(sym, START_1M - pd.Timedelta(days=45), END)
            _save(oi, RAW / "oi" / f"{sym}.parquet")
            rec = {"sym": sym, "n": n, "k1m": len(d1), "k1d": len(dd), "funding": len(fu), "oi": len(oi),
                   "first_1m": str(d1.event_ts.min()) if len(d1) else None, "secs": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001 - log and continue; a rerun retries the symbol
            rec = {"sym": sym, "n": n, "error": repr(e)[:300]}
        with wlock:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(rec, flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda a: one(*a), list(enumerate(syms))))


def status() -> None:
    syms = universe()
    have = [s for s in syms if (RAW / "oi" / f"{s}.parquet").is_file()]
    size = sum(p.stat().st_size for p in RAW.rglob("*.parquet")) / 1e9 if RAW.exists() else 0
    print(f"{len(have)}/{len(syms)} symbols complete, raw {size:.2f} GB")


if __name__ == "__main__":
    {"fetch": fetch, "status": status}[sys.argv[1]]()
