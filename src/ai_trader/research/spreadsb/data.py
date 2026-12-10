"""SPREADSB data: the few public series phase B needs that the program's caches do not hold.

* Bybit public v5 (no keys): last / index / mark 5m klines of EWYUSDT and KODEX200USDT since listing (session timing of the
  index-driven marks), last 5m klines of the PAXG / IBIT legs over the 1 s recorder window, and 50-level order-book snapshots
  (depth and quoted spread by session) appended to raw/books.jsonl.
* yfinance 1h closes for the fixed h1 factor panel (BTC-USD, ETH-USD, GC=F, QQQ, TLT, CL=F, EURUSD=X).

Never SPY / SPYUSDT. Nothing here touches .env, keys, the lake or the recorders.

    python -m ai_trader.research.spreadsb.data fetch      # klines + yfinance 1h (idempotent)
    python -m ai_trader.research.spreadsb.data books [N GAP]   # N depth snapshots GAP seconds apart
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from ai_trader.research.spreads2 import core as C

OUT = C.ROOT / "data" / "research" / "spreadsb"
RAW = OUT / "raw"
BYBIT = "https://api.bybit.com"
PATHS = {"last": "/v5/market/kline", "index": "/v5/market/index-price-kline", "mark": "/v5/market/mark-price-kline",
         "book": "/v5/market/orderbook"}
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})
SESSION_SYMS = ("EWYUSDT", "KODEX200USDT")
REC_SYMS = ("PAXGUSDT", "PAXGPERP", "IBITUSDT", "BTCUSDT", "EWYUSDT", "KODEX200USDT")
BOOK_SYMS = ("EWYUSDT", "KODEX200USDT", "PAXGPERP", "PAXGUSDT", "IBITUSDT")
YF_H1 = ("BTC-USD", "ETH-USD", "GC=F", "QQQ", "TLT", "CL=F", "EURUSD=X")


def _get(kind: str, params: dict) -> dict:
    import requests

    if params.get("symbol") in FORBIDDEN:
        raise RuntimeError("forbidden symbol")
    for k in range(6):
        try:
            r = requests.get(BYBIT + PATHS[kind], params=params, timeout=25, headers={"User-Agent": "AI_Trader research"})
            js = r.json()
            if js.get("retCode") == 0:
                time.sleep(0.15)
                return js["result"]
            time.sleep(1 + 2 * k)
        except (OSError, ValueError):
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"failed {kind} {params}")


def klines(sym: str, kind: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """5m bars with open time in [start, end) (closed bars only)."""
    step = pd.Timedelta(minutes=5)
    end = min(end, pd.Timestamp.now(tz="UTC").floor(step) - step)
    rows, cur = [], start
    while cur < end:
        hi = min(cur + step * 1000, end)
        res = _get(kind, {"category": "linear", "symbol": sym, "interval": "5", "start": int(cur.timestamp() * 1000),
                          "end": int(hi.timestamp() * 1000) - 1, "limit": 1000})
        rows += res.get("list", [])
        cur = hi
    cols = ["event_ts", "open", "high", "low", "close"] + (["volume", "turnover"] if kind == "last" else [])
    if not rows:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame([r[: len(cols)] for r in rows], columns=cols)
    d["event_ts"] = pd.to_datetime(d.event_ts.astype("int64"), unit="ms", utc=True)
    d = d.astype({c: float for c in cols[1:]}).drop_duplicates("event_ts").sort_values("event_ts")
    d["known_ts"] = pd.Timestamp.now(tz="UTC")
    return d[(d.event_ts >= start) & (d.event_ts < end)].reset_index(drop=True)


def book(sym: str, depth: int = 50) -> dict:
    r = _get("book", {"category": "linear", "symbol": sym, "limit": depth})
    bids = [(float(p), float(q)) for p, q in r.get("b", [])]
    asks = [(float(p), float(q)) for p, q in r.get("a", [])]
    out = {"symbol": sym, "ts": pd.to_datetime(int(r.get("ts", 0)), unit="ms", utc=True).isoformat(),
           "known_ts": pd.Timestamp.now(tz="UTC").isoformat(), "bids": bids, "asks": asks}
    if bids and asks:
        mid = 0.5 * (bids[0][0] + asks[0][0])
        out.update(mid=mid, spread_bp=(asks[0][0] - bids[0][0]) / mid * 1e4, l1_bid_usd=bids[0][0] * bids[0][1],
                   l1_ask_usd=asks[0][0] * asks[0][1])
        for bp in (10, 25, 50, 100):
            out[f"depth_usd_{bp}bp"] = float(sum(p * q for p, q in bids if p >= mid * (1 - bp / 1e4)) +
                                             sum(p * q for p, q in asks if p <= mid * (1 + bp / 1e4)))
    return out


def snapshot_books(n: int = 1, gap: float = 0.0) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    k = 0
    with (RAW / "books.jsonl").open("a", encoding="utf-8") as f:
        for i in range(n):
            for s in BOOK_SYMS:
                f.write(json.dumps(book(s)) + "\n")
                k += 1
            if i < n - 1:
                time.sleep(gap)
    return k


def fetch() -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    log = {}
    now = pd.Timestamp.now(tz="UTC")
    for s in SESSION_SYMS:
        for kind in ("last", "index", "mark"):
            d = klines(s, kind, pd.Timestamp("2026-05-01", tz="UTC"), now)
            d.to_parquet(RAW / f"{kind}_5m_{s}.parquet", compression="zstd")
            log[f"{kind}_{s}"] = len(d)
    for s in REC_SYMS:
        d = klines(s, "last", pd.Timestamp("2026-12-09 00:00", tz="UTC"), now)
        d.to_parquet(RAW / f"recwin_5m_{s}.parquet", compression="zstd")
        log[f"recwin_{s}"] = len(d)
    log["yf_h1"] = fetch_yf_h1()
    (RAW / "fetch_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    return log


def fetch_yf_h1() -> dict:
    import yfinance as yf

    out = {}
    end = pd.Timestamp("2026-12-09")
    for tk in YF_H1:
        p = RAW / f"yf1h_{tk.replace('=', '_')}.parquet"
        if p.is_file():
            out[tk] = "cached"
            continue
        frames, st = [], end - pd.Timedelta(days=725)
        while st < end:
            e = min(st + pd.Timedelta(days=180), end)
            try:
                h = yf.Ticker(tk).history(start=st.strftime("%Y-%m-%d"), end=e.strftime("%Y-%m-%d"), interval="1h",
                                          auto_adjust=True, actions=False, prepost=False)
                if h is not None and not h.empty:
                    ts = pd.DatetimeIndex(h.index)
                    ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")
                    frames.append(pd.DataFrame({"ts": ts, "close": h.Close.to_numpy(float)}))
            except Exception as ex:  # noqa: BLE001
                print(tk, "chunk error", st, ex, flush=True)
            time.sleep(0.8)
            st = e
        if frames:
            d = pd.concat(frames).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
            d.to_parquet(p, compression="zstd")
            out[tk] = len(d)
    return out


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / f"{name}.parquet")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["fetch"]:
        print(fetch())
    elif a[:1] == ["books"]:
        n = int(a[1]) if len(a) > 1 else 1
        g = float(a[2]) if len(a) > 2 else 0.0
        print(snapshot_books(n, g))
    else:
        print(__doc__)
