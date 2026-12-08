"""TSX data: Bybit public v5 linear perps and yfinance cash bars for SpaceX (SPCX) and Tesla (TSLA).

    uv run python -m ai_trader.research.tsx.data fetch [--no-yahoo] [--no-bybit]

Idempotent: every file under data/research/tsx/raw/ is extended from its last stored bar (a short overlap is re-fetched and
replaces older rows, so a bar that was still forming at the previous run is overwritten by its final version). Only bars
that are closed at fetch time (open + interval <= now) are stored. Each row carries `known_ts`, the local receive time of
the response that delivered it (point in time: a bar is usable at max(close_ts, known_ts) in a live replay; for history
the close time is the cut).

Sources (public, no keys, GET only):
  Bybit  /v5/market/kline (last), /v5/market/mark-price-kline, /v5/market/index-price-kline, /v5/market/funding/history,
         /v5/market/open-interest. <= 5 requests/s, User-Agent "AI_Trader desk". Symbols SPCXUSDT, TSLAUSDT only.
  Yahoo  yfinance Ticker.history for SPCX and TSLA: 5m (last 60 days, 7-day chunks), 1m (last 29 days, 7-day chunks),
         1d (from 2026-04-01). Extended hours included (prepost); `session` tags regular vs extended bars. >= 1.5 s between
         Yahoo requests. Never SPY / SPYUSDT.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ai_trader.core.config import load

ROOT = load().root
BASE = ROOT / "data" / "research" / "tsx"
RAW = BASE / "raw"
BYBIT = "https://api.bybit.com"
UA = {"User-Agent": "AI_Trader desk"}
PERPS = {"SPCX": "SPCXUSDT", "TSLA": "TSLAUSDT"}
FACTOR = {"QQQ": "QQQUSDT"}   # market factor only (5m last); never SPY / SPYUSDT
CASH = ("SPCX", "TSLA")
ALLOWED = frozenset({"/v5/market/kline", "/v5/market/mark-price-kline", "/v5/market/index-price-kline",
                     "/v5/market/funding/history", "/v5/market/open-interest", "/v5/market/orderbook",
                     "/v5/market/instruments-info", "/v5/market/tickers"})
START = {"SPCXUSDT": pd.Timestamp("2026-06-15", tz="UTC"), "TSLAUSDT": pd.Timestamp("2026-06-01", tz="UTC"),
         "QQQUSDT": pd.Timestamp("2026-06-01", tz="UTC")}
TF_MIN = {"1m": 1, "5m": 5, "1h": 60}
KLINE_PATH = {"last": "/v5/market/kline", "mark": "/v5/market/mark-price-kline", "index": "/v5/market/index-price-kline"}
_last = [0.0]
MIN_GAP = 0.22   # <= 5 requests / s across all threads
WORKERS = 4      # keep-alive sessions in flight (each request takes ~1 s, so ~4 req/s)
YAHOO_GAP = 1.5


# ------------------------------------------------------------------------------------------------------------ bybit
_tls = threading.local()
_lock = threading.Lock()


def _session():
    import requests

    if getattr(_tls, "s", None) is None:
        _tls.s = requests.Session()
        _tls.s.headers.update(UA)
    return _tls.s


def _get(path: str, params: dict) -> dict:
    """Throttled GET (global gap MIN_GAP across threads, i.e. <= 5 requests/s) over a keep-alive session."""
    if path not in ALLOWED:
        raise RuntimeError(f"{path} is not a whitelisted public endpoint")
    if params.get("symbol") not in (None, *PERPS.values(), *FACTOR.values()):
        raise RuntimeError(f"symbol {params.get('symbol')} is outside the TSX scope")
    err = None
    for k in range(6):
        with _lock:
            gap = MIN_GAP - (time.time() - _last[0])
            if gap > 0:
                time.sleep(gap)
            _last[0] = time.time()
        try:
            r = _session().get(f"{BYBIT}{path}", params=params, timeout=20)
            js = r.json()
            if js.get("retCode") == 0:
                return js["result"]
            if js.get("retCode") in (10006, 10016, 10000):   # rate limit / transient service errors
                time.sleep(2 + 2 * k)
                continue
            raise RuntimeError(f"{path} {params}: {js.get('retCode')} {js.get('retMsg')}")
        except (OSError, ValueError) as e:
            err = e
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"failed {path} {params}: {err}")


def klines(sym: str, tf: str, start: pd.Timestamp, end: pd.Timestamp, kind: str = "last") -> pd.DataFrame:
    """Closed bars with open time in [start, end) (end is clipped to the last closed bar at call time)."""
    step = pd.Timedelta(minutes=TF_MIN[tf])
    now = pd.Timestamp.now(tz="UTC")
    end = min(end, now.floor(step) if tf != "1h" else now.floor("h"))  # bars opening at/after `end` are not closed yet
    chunks = []
    cur = start
    while cur < end:
        chunks.append((cur, min(cur + step * 1000, end) - pd.Timedelta(milliseconds=1)))
        cur = cur + step * 1000

    def one(c: tuple) -> list:
        res = _get(KLINE_PATH[kind], {"category": "linear", "symbol": sym, "interval": str(TF_MIN[tf]),
                                      "start": int(c[0].timestamp() * 1000), "end": int(c[1].timestamp() * 1000), "limit": 1000})
        return res.get("list", [])

    rows: list[list] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for part in ex.map(one, chunks):
            rows += part
    kt = pd.Timestamp.now(tz="UTC")
    cols = ["event_ts", "open", "high", "low", "close"] + (["volume", "turnover"] if kind == "last" else [])
    if not rows:
        return pd.DataFrame(columns=cols + ["known_ts"])
    d = pd.DataFrame([r[: len(cols)] for r in rows], columns=["t"] + cols[1:])
    d["event_ts"] = pd.to_datetime(d.pop("t").astype("int64"), unit="ms", utc=True)
    d = d.astype({c: "float64" for c in cols[1:]})
    d = d.drop_duplicates("event_ts").sort_values("event_ts")
    d = d[(d.event_ts >= start) & (d.event_ts < end)]
    d["known_ts"] = kt
    return d[cols + ["known_ts"]].reset_index(drop=True)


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
    if not rows:
        return pd.DataFrame(columns=["event_ts", "rate", "known_ts"])
    d = pd.DataFrame(rows)
    d = pd.DataFrame({"event_ts": pd.to_datetime(d.fundingRateTimestamp.astype("int64"), unit="ms", utc=True),
                      "rate": d.fundingRate.astype(float)})
    d["known_ts"] = pd.Timestamp.now(tz="UTC")
    return d.drop_duplicates("event_ts").sort_values("event_ts").reset_index(drop=True)


def open_interest(sym: str, start: pd.Timestamp, end: pd.Timestamp, interval: str = "1h") -> pd.DataFrame:
    rows: list[dict] = []
    cursor = ""
    for _ in range(500):
        p = {"category": "linear", "symbol": sym, "intervalTime": interval, "startTime": int(start.timestamp() * 1000),
             "endTime": int(end.timestamp() * 1000), "limit": 200}
        if cursor:
            p["cursor"] = cursor
        res = _get("/v5/market/open-interest", p)
        rows += res.get("list", [])
        cursor = res.get("nextPageCursor") or ""
        if not cursor or not res.get("list"):
            break
    if not rows:
        return pd.DataFrame(columns=["event_ts", "oi", "known_ts"])
    d = pd.DataFrame({"event_ts": pd.to_datetime([int(x["timestamp"]) for x in rows], unit="ms", utc=True),
                      "oi": [float(x["openInterest"]) for x in rows]})
    d["known_ts"] = pd.Timestamp.now(tz="UTC")
    return d.drop_duplicates("event_ts").sort_values("event_ts").reset_index(drop=True)


def orderbook_snapshot(sym: str, depth: int = 50) -> dict:
    r = _get("/v5/market/orderbook", {"category": "linear", "symbol": sym, "limit": depth})
    bids = [(float(p), float(q)) for p, q in r.get("b", [])]
    asks = [(float(p), float(q)) for p, q in r.get("a", [])]
    return {"symbol": sym, "ts": pd.to_datetime(int(r.get("ts", 0)), unit="ms", utc=True).isoformat(),
            "bid": bids[0][0] if bids else None, "ask": asks[0][0] if asks else None, "bids": bids[:10], "asks": asks[:10]}


# ------------------------------------------------------------------------------------------------------------ store
def _path(*parts: str) -> Path:
    p = RAW.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _merge(path: Path, new: pd.DataFrame, key: str = "event_ts") -> tuple[int, int]:
    if path.is_file():
        old = pd.read_parquet(path)
        both = pd.concat([old, new]) if len(new) else old
        n0 = len(old)
    else:
        both, n0 = new, 0
    both = both.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)
    if len(both):
        both.to_parquet(path, compression="zstd")
    return n0, len(both)


def _resume(path: Path, default: pd.Timestamp, overlap: pd.Timedelta) -> pd.Timestamp:
    if path.is_file():
        old = pd.read_parquet(path, columns=["event_ts"])
        if len(old):
            return max(old.event_ts.max() - overlap, default)
    return default


def fetch_bybit(log: dict) -> None:
    now = pd.Timestamp.now(tz="UTC")
    for sym in FACTOR.values():
        p = _path("bybit", f"last_5m_{sym}.parquet")
        st = _resume(p, START[sym], pd.Timedelta(minutes=15))
        d = klines(sym, "5m", st, now, "last")
        n0, n1 = _merge(p, d)
        log[p.name] = {"from": str(st), "fetched": len(d), "rows_before": n0, "rows_after": n1}
        print(p.name, log[p.name], flush=True)
    for sym in PERPS.values():
        for tf in ("1m", "5m"):
            for kind in ("last", "mark", "index"):
                if tf == "1m" and kind == "mark":
                    continue   # mark at 5m is enough for the funding / basis description
                p = _path("bybit", f"{kind}_{tf}_{sym}.parquet")
                st = _resume(p, START[sym], pd.Timedelta(minutes=3 * TF_MIN[tf]))
                d = klines(sym, tf, st, now, kind)
                n0, n1 = _merge(p, d)
                log[p.name] = {"from": str(st), "fetched": len(d), "rows_before": n0, "rows_after": n1}
                print(p.name, log[p.name], flush=True)
        p = _path("bybit", f"funding_{sym}.parquet")
        st = _resume(p, START[sym] - pd.Timedelta(days=1), pd.Timedelta(hours=16))
        d = funding(sym, st, now)
        log[p.name] = {"from": str(st), "fetched": len(d), "rows": _merge(p, d)[1]}
        p = _path("bybit", f"oi_1h_{sym}.parquet")
        st = _resume(p, START[sym], pd.Timedelta(hours=3))
        d = open_interest(sym, st, now, "1h")
        log[p.name] = {"from": str(st), "fetched": len(d), "rows": _merge(p, d)[1]}
        snap = orderbook_snapshot(sym)
        snap["known_ts"] = now.isoformat()
        with _path("bybit", "book_snapshots.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(snap) + "\n")


# ------------------------------------------------------------------------------------------------------------ yahoo
def _yahoo_frame(h: pd.DataFrame, interval: str) -> pd.DataFrame:
    if h is None or h.empty:
        return pd.DataFrame(columns=["event_ts", "open", "high", "low", "close", "volume", "session", "known_ts"])
    d = h.reset_index()
    tcol = "Datetime" if "Datetime" in d.columns else "Date"
    ts = pd.to_datetime(d[tcol])
    ts = ts.dt.tz_localize("America/New_York") if ts.dt.tz is None else ts
    et = ts.dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    out = pd.DataFrame({"event_ts": ts.dt.tz_convert("UTC"), "open": d["Open"].astype(float), "high": d["High"].astype(float),
                        "low": d["Low"].astype(float), "close": d["Close"].astype(float), "volume": d["Volume"].astype(float)})
    out["session"] = "regular" if interval == "1d" else (((mins >= 570) & (mins < 960)).map({True: "regular", False: "extended"}))
    out["known_ts"] = pd.Timestamp.now(tz="UTC")
    return out


def fetch_yahoo(log: dict) -> None:
    import yfinance as yf

    now = pd.Timestamp.now(tz="UTC")
    plan = {"5m": (pd.Timedelta(days=59), pd.Timedelta(days=7)), "1m": (pd.Timedelta(days=29), pd.Timedelta(days=7))}
    for tk in CASH:
        t = yf.Ticker(tk)
        for interval, (back, chunk) in plan.items():
            p = _path("yahoo", f"{tk}_{interval}.parquet")
            st = now - back   # always the whole window Yahoo still serves: re-fills chunks that came back empty last time
            parts = []
            cur = st
            while cur < now:
                stop = min(cur + chunk, now)
                for attempt in range(3):
                    try:
                        h = t.history(interval=interval, start=cur.to_pydatetime(), end=stop.to_pydatetime(), prepost=True,
                                      auto_adjust=False, actions=False)
                    except Exception as e:  # noqa: BLE001 - one failed chunk is logged, the rest continue
                        h = None
                        log.setdefault("yahoo_errors", []).append(f"{tk} {interval} {cur}: {str(e)[:160]}")
                    time.sleep(YAHOO_GAP * (1 + 2 * attempt))
                    if h is not None and not h.empty:
                        parts.append(_yahoo_frame(h, interval))
                        break
                    if stop - cur < pd.Timedelta(days=3) and cur.dayofweek >= 5:
                        break   # a weekend-only tail chunk is legitimately empty
                else:
                    log.setdefault("yahoo_empty_chunks", []).append(f"{tk} {interval} {cur} -> {stop}")
                cur = stop
            d = pd.concat(parts) if parts else _yahoo_frame(None, interval)
            step = pd.Timedelta(minutes=TF_MIN[interval])
            d = d[d.event_ts + step <= now]           # closed bars only
            n0, n1 = _merge(p, d)
            log[p.name] = {"from": str(st), "fetched": len(d), "rows_before": n0, "rows_after": n1}
            print(p.name, log[p.name], flush=True)
        p = _path("yahoo", f"{tk}_1d.parquet")
        h = t.history(interval="1d", start="2026-04-01", prepost=False, auto_adjust=False, actions=False)
        d = _yahoo_frame(h, "1d")
        d = d[d.event_ts.dt.date < now.date()]      # today's daily bar is still forming
        log[p.name] = {"fetched": len(d), "rows": _merge(p, d)[1]}
        time.sleep(YAHOO_GAP)


def fetch(bybit: bool = True, yahoo: bool = True) -> dict:
    log: dict = {"run_ts": pd.Timestamp.now(tz="UTC").isoformat()}
    if bybit:
        fetch_bybit(log)
    if yahoo:
        fetch_yahoo(log)
    with _path("fetch_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, default=str) + "\n")
    return log


# ------------------------------------------------------------------------------------------------------------ readers
def perp(sym: str, tf: str = "5m", kind: str = "last") -> pd.DataFrame:
    """Perp klines indexed by bar open time. 1h bars are aggregated from the stored 5m bars (open first, high max, low min,
    close last, volume / turnover summed; an hour is kept only when all twelve 5m bars exist)."""
    name = PERPS.get(sym, FACTOR.get(sym, sym))
    if tf == "1h":
        d = pd.read_parquet(RAW / "bybit" / f"{kind}_5m_{name}.parquet").set_index("event_ts").sort_index()
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        agg.update({c: "sum" for c in ("volume", "turnover") if c in d.columns})
        g = d.resample("1h", label="left", closed="left")
        h = g.agg(agg)
        h["known_ts"] = g.known_ts.max()
        return h[g.close.count() == 12]
    return pd.read_parquet(RAW / "bybit" / f"{kind}_{tf}_{name}.parquet").set_index("event_ts")


def funding_rates(sym: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / "bybit" / f"funding_{PERPS.get(sym, sym)}.parquet")


def oi(sym: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / "bybit" / f"oi_1h_{PERPS.get(sym, sym)}.parquet").set_index("event_ts")


def cash(tk: str, interval: str = "5m") -> pd.DataFrame:
    p = RAW / "yahoo" / f"{tk}_{interval}.parquet"
    return pd.read_parquet(p).set_index("event_ts") if p.is_file() else pd.DataFrame()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "fetch":
        out = fetch(bybit="--no-bybit" not in a, yahoo="--no-yahoo" not in a)
        print(json.dumps({k: v for k, v in out.items() if k == "yahoo_errors"}, indent=1))
