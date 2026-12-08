"""PAIRS data: Bybit public v5 klines / funding / order-book snapshots for the PAIRS universe, yfinance daily futures.

    uv run python -m ai_trader.research.pairs.data fetch [--no-yahoo] [--no-bybit] [--only SYM,SYM]
    uv run python -m ai_trader.research.pairs.data books [--rounds 3 --gap 300]

Idempotent: each raw file under data/research/pairs/raw/ is extended from its last stored bar (a short overlap is re-fetched
and replaces older rows). Only closed bars are stored; each row carries `known_ts` (receive time). Public GET endpoints only,
<= 5 requests / s over keep-alive sessions, User-Agent "AI_Trader desk", symbols restricted to the PAIRS universe. Never
SPY / SPYUSDT. yfinance: CL=F, BZ=F, GC=F daily (continuous front contracts).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.pairs import universe as U

RAW = U.BASE / "raw"
BYBIT = "https://api.bybit.com"
UA = {"User-Agent": "AI_Trader desk"}
ALLOWED = frozenset({"/v5/market/kline", "/v5/market/index-price-kline", "/v5/market/funding/history",
                     "/v5/market/orderbook", "/v5/market/instruments-info", "/v5/market/tickers",
                     "/v5/market/index-price-components"})
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})
YAHOO = ("CL=F", "BZ=F", "GC=F")
TF_MIN = {"1m": 1, "5m": 5, "1h": 60}
KLINE_PATH = {"last": "/v5/market/kline", "index": "/v5/market/index-price-kline"}
MIN_GAP = 0.22
WORKERS = 12   # Bybit REST is slow (~1-4 s a call); the global MIN_GAP still caps the rate at <= 5 requests / s
_last = [0.0]
_tls = threading.local()
_lock = threading.Lock()


def _session():
    import requests

    if getattr(_tls, "s", None) is None:
        _tls.s = requests.Session()
        _tls.s.headers.update(UA)
    return _tls.s


def _get(path: str, params: dict) -> dict:
    if path not in ALLOWED:
        raise RuntimeError(f"{path} is not a whitelisted public endpoint")
    sym = params.get("symbol")
    if sym in FORBIDDEN or (sym is not None and sym not in U.SYMBOLS):
        raise RuntimeError(f"symbol {sym} is outside the PAIRS scope")
    err = None
    for k in range(6):
        with _lock:
            gap = MIN_GAP - (time.time() - _last[0])
            if gap > 0:
                time.sleep(gap)
            _last[0] = time.time()
        try:
            r = _session().get(f"{BYBIT}{path}", params=params, timeout=25)
            js = r.json()
            if js.get("retCode") == 0:
                return js["result"]
            if js.get("retCode") in (10006, 10016, 10000):
                time.sleep(2 + 2 * k)
                continue
            raise RuntimeError(f"{path} {params}: {js.get('retCode')} {js.get('retMsg')}")
        except (OSError, ValueError) as e:
            err = e
            time.sleep(1 + 2 * k)
    raise RuntimeError(f"failed {path} {params}: {err}")


def klines(sym: str, tf: str, start: pd.Timestamp, end: pd.Timestamp, kind: str = "last") -> pd.DataFrame:
    """Closed bars with open time in [start, end)."""
    step = pd.Timedelta(minutes=TF_MIN[tf])
    now = pd.Timestamp.now(tz="UTC")
    end = min(end, now.floor(step))
    chunks = []
    cur = start
    while cur < end:
        chunks.append((cur, min(cur + step * 1000, end) - pd.Timedelta(milliseconds=1)))
        cur = cur + step * 1000

    def one(c: tuple) -> list:
        res = _get(KLINE_PATH[kind], {"category": "linear", "symbol": sym, "interval": str(TF_MIN[tf]) if tf != "1h" else "60",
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
    for _ in range(400):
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


def orderbook_snapshot(sym: str, depth: int = 50) -> dict:
    r = _get("/v5/market/orderbook", {"category": "linear", "symbol": sym, "limit": depth})
    bids = [(float(p), float(q)) for p, q in r.get("b", [])]
    asks = [(float(p), float(q)) for p, q in r.get("a", [])]
    out = {"symbol": sym, "ts": pd.to_datetime(int(r.get("ts", 0)), unit="ms", utc=True).isoformat(),
           "known_ts": pd.Timestamp.now(tz="UTC").isoformat(), "bid": bids[0][0] if bids else None,
           "ask": asks[0][0] if asks else None, "bids": bids[:25], "asks": asks[:25]}
    if bids and asks:
        mid = 0.5 * (bids[0][0] + asks[0][0])
        out["mid"] = mid
        out["spread_bp"] = (asks[0][0] - bids[0][0]) / mid * 1e4
        for bp in (5, 10, 25):
            out[f"depth_usd_{bp}bp"] = float(sum(p * q for p, q in bids if p >= mid * (1 - bp / 1e4)) +
                                             sum(p * q for p, q in asks if p <= mid * (1 + bp / 1e4)))
    return out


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
    if len(both):   # atomic replace: readers never see a half-written file
        tmp = path.with_suffix(".tmp.parquet")
        both.to_parquet(tmp, compression="zstd")
        tmp.replace(path)
    return n0, len(both)


def _resume(path: Path, default: pd.Timestamp, overlap: pd.Timedelta) -> pd.Timestamp:
    if path.is_file():
        old = pd.read_parquet(path, columns=["event_ts"])
        if len(old):
            return max(old.event_ts.max() - overlap, default)
    return default


def fetch_bybit(log: dict, only: set | None = None) -> None:
    now = pd.Timestamp.now(tz="UTC")
    jobs = [(s, "5m", "last", st) for s, st in U.START_5M.items()]
    jobs += [(s, "1h", "last", st) for s, st in U.START_1H.items()]
    jobs += [(s, "5m", "index", U.START_5M[s]) for s in U.INDEX_5M]
    for sym, tf, kind, st0 in jobs:
        if only and sym not in only:
            continue
        p = _path("bybit", f"{kind}_{tf}_{sym}.parquet")
        st = _resume(p, pd.Timestamp(st0, tz="UTC"), pd.Timedelta(minutes=3 * TF_MIN[tf]))
        t0 = time.time()
        d = klines(sym, tf, st, now, kind)
        n0, n1 = _merge(p, d)
        log[p.name] = {"from": str(st), "fetched": len(d), "rows_before": n0, "rows_after": n1, "sec": round(time.time() - t0, 1)}
        print(p.name, log[p.name], flush=True)
    for sym, st0 in U.START_5M.items():
        if (only and sym not in only) or "-" in sym:   # dated futures have no funding
            continue
        p = _path("bybit", f"funding_{sym}.parquet")
        st = _resume(p, pd.Timestamp(st0, tz="UTC") - pd.Timedelta(days=1), pd.Timedelta(hours=16))
        d = funding(sym, st, now)
        log[p.name] = {"from": str(st), "fetched": len(d), "rows": _merge(p, d)[1]}
        print(p.name, log[p.name], flush=True)


def snapshot_books(rounds: int = 1, gap: float = 0.0, symbols: list[str] | None = None) -> int:
    syms = symbols or sorted(U.START_5M)
    n = 0
    for r in range(rounds):
        with _path("bybit", "book_snapshots.jsonl").open("a", encoding="utf-8") as f:
            for s in syms:
                try:
                    f.write(json.dumps(orderbook_snapshot(s)) + "\n")
                    n += 1
                except RuntimeError as e:
                    print(f"book {s}: {e}", flush=True)
        if r < rounds - 1:
            time.sleep(gap)
    return n


def fetch_yahoo(log: dict) -> None:
    import yfinance as yf

    for tk in YAHOO:
        h = yf.Ticker(tk).history(start="2007-07-01", interval="1d", auto_adjust=False, actions=False)
        time.sleep(1.5)
        if h is None or h.empty:
            log[tk] = "empty"
            continue
        d = h.reset_index()
        ts = pd.to_datetime(d["Date"])
        ts = ts.dt.tz_localize("America/New_York") if ts.dt.tz is None else ts
        out = pd.DataFrame({"date": ts.dt.tz_convert("America/New_York").dt.date.astype(str), "open": d.Open.astype(float),
                            "high": d.High.astype(float), "low": d.Low.astype(float), "close": d.Close.astype(float),
                            "volume": d.Volume.astype(float)})
        out = out[pd.to_datetime(out.date) < pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)]   # today forming
        out["known_ts"] = pd.Timestamp.now(tz="UTC")
        p = _path("yahoo", f"{tk.replace('=', '_')}_1d.parquet")
        log[p.name] = {"rows": _merge(p, out, key="date")[1]}
        print(p.name, log[p.name], flush=True)


def fetch(bybit: bool = True, yahoo: bool = True, only: set | None = None) -> dict:
    log: dict = {"run_ts": pd.Timestamp.now(tz="UTC").isoformat()}
    if bybit:
        fetch_bybit(log, only)
    if yahoo:
        fetch_yahoo(log)
    with _path("fetch_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, default=str) + "\n")
    return log


# ------------------------------------------------------------------------------------------------------------ readers
def bars(sym: str, tf: str = "5m", kind: str = "last", prefer_5m: bool = False) -> pd.DataFrame:
    """Klines indexed by open time. 1h: the directly fetched 1h file if present (unless prefer_5m), else aggregated from
    complete 5m hours."""
    p5 = RAW / "bybit" / f"{kind}_5m_{sym}.parquet"
    p1 = RAW / "bybit" / f"{kind}_1h_{sym}.parquet"
    if tf == "1h" and p1.is_file() and not prefer_5m:
        return pd.read_parquet(p1).set_index("event_ts").sort_index()
    if tf == "1h" and p5.is_file():
        d = pd.read_parquet(p5).set_index("event_ts").sort_index()
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        agg.update({c: "sum" for c in ("volume", "turnover") if c in d.columns})
        g = d.resample("1h", label="left", closed="left")
        h = g.agg(agg)
        h["known_ts"] = g.known_ts.max()
        return h[g.close.count() == 12]
    return pd.read_parquet(RAW / "bybit" / f"{kind}_{tf}_{sym}.parquet").set_index("event_ts").sort_index()


def funding_rates(sym: str) -> pd.DataFrame:
    p = RAW / "bybit" / f"funding_{sym}.parquet"
    return pd.read_parquet(p) if p.is_file() else pd.DataFrame(columns=["event_ts", "rate"])


def books() -> pd.DataFrame:
    p = RAW / "bybit" / "book_snapshots.jsonl"
    if not p.is_file():
        return pd.DataFrame()
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return pd.DataFrame([{k: v for k, v in r.items() if k not in ("bids", "asks")} for r in rows])


def half_spread_bp(sym: str) -> float:
    b = books()
    if b.empty or "spread_bp" not in b:
        return float("nan")
    x = b.loc[b.symbol == sym, "spread_bp"]
    return float(np.nanmedian(x) / 2) if len(x) else float("nan")


def yahoo(tk: str) -> pd.DataFrame:
    p = RAW / "yahoo" / f"{tk.replace('=', '_')}_1d.parquet"
    return pd.read_parquet(p).set_index("date") if p.is_file() else pd.DataFrame()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "fetch":
        only = set(a[a.index("--only") + 1].split(",")) if "--only" in a else None
        fetch(bybit="--no-bybit" not in a, yahoo="--no-yahoo" not in a, only=only)
    elif a and a[0] == "books":
        rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else 1
        gap = float(a[a.index("--gap") + 1]) if "--gap" in a else 0.0
        print(snapshot_books(rounds, gap))
