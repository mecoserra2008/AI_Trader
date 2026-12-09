"""SPREADS3 data: yfinance daily / 1h (cash legs, FX, futures, crypto references) and Bybit public v5 5m klines, funding
and book snapshots (linear + spot) for the bybit5 candidates. Read-only public endpoints; never SPY / SPYUSDT.

    python -m ai_trader.research.spreads3.data fetch [--yahoo] [--bybit] [--books N]

Files (data/research/spreads3/raw/, git-ignored, a few tens of MB):
  yahoo/<TICKER>_1d.parquet   date (exchange-local trading date), open high low close (dividend / split adjusted), volume
  yahoo/<TICKER>_1h.parquet   ts (bar open, UTC), open high low close volume (auto-adjusted), last 730 days
  bybit/last_5m_<SYM>.parquet event_ts, open, high, low, close, volume, turnover, known_ts  (SPREADS2 RAW_DIRS layout)
  bybit/funding_<SYM>.parquet event_ts, rate, known_ts
  bybit/book_snapshots.jsonl  PAIRS orderbook_snapshot rows
Spot symbols are stored as SPOT_<SYM>.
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

from ai_trader.research.pairs import universe as PU
from ai_trader.research.spreads3 import universe as U

RAW = PU.ROOT / "data" / "research" / "spreads3" / "raw"
YDIR, BDIR = RAW / "yahoo", RAW / "bybit"
OLD_BYBIT = (PU.ROOT / "data" / "research" / "pairs" / "raw" / "bybit", PU.ROOT / "data" / "research" / "tsx" / "raw" / "bybit")
BYBIT = "https://api.bybit.com"
ALLOWED = frozenset({"/v5/market/kline", "/v5/market/funding/history", "/v5/market/orderbook"})
START_YF = "2014-01-01"
END = pd.Timestamp("2026-12-08", tz="UTC")  # panels end here (last complete UTC day 12-07)
MIN_GAP = 0.25
_lock = threading.Lock()
_last = [0.0]

FX = ("AUDUSD=X", "TWD=X", "HKD=X", "EURUSD=X", "DKK=X", "GBPUSD=X")
H1_YF = ("GLD", "ETHA")
# bybit5 symbols (linear unless SPOT_) and their fetch start (listing or 2025-01-01)
BYBIT5 = ("TMFUSDT", "TBTUSDT", "TLTUSDT", "TZAUSDT", "IWMUSDT", "AMDLUSDT", "AMDSTOCKUSDT", "SMHUSDT", "SOXXUSDT",
          "EWYUSDT", "KODEX200USDT", "ETHBTCUSDT", "USDCUSDT", "BTCPERP", "BTCUSDT", "ETHUSDT", "SPOT_BTCUSDT", "XAUUSDT")
FLOOR_START = pd.Timestamp("2025-01-01", tz="UTC")


def yahoo_tickers() -> list[str]:
    out = set(FX)
    for c in U.C:
        if c.src != "yfd":
            continue
        for leg in (c.a, c.b):
            out.update(leg.split("+"))
    out.update(H1_YF)  # daily too (half-spread estimator)
    assert not out & U.FORBIDDEN
    return sorted(out)


# ------------------------------------------------------------------------------------------------------------ yahoo
def _yf_frame(h: pd.DataFrame, daily: bool) -> pd.DataFrame:
    d = h.reset_index()
    tcol = "Date" if "Date" in d.columns else "Datetime"
    ts = pd.to_datetime(d[tcol])
    out = pd.DataFrame({"open": d.Open.astype(float), "high": d.High.astype(float), "low": d.Low.astype(float),
                        "close": d.Close.astype(float), "volume": d.Volume.astype(float)})
    if daily:
        out.insert(0, "date", ts.dt.tz_localize(None).dt.normalize() if ts.dt.tz is not None else ts.dt.normalize())
    else:
        out.insert(0, "ts", ts.dt.tz_convert("UTC") if ts.dt.tz is not None else ts.dt.tz_localize("UTC"))
    out["known_ts"] = pd.Timestamp.now(tz="UTC")
    return out


def fetch_yahoo(tickers: list[str] | None = None, hourly: bool = True) -> dict:
    import yfinance as yf

    YDIR.mkdir(parents=True, exist_ok=True)
    log = {}
    for tk in tickers or yahoo_tickers():
        p = YDIR / f"{tk.replace('=', '_')}_1d.parquet"
        try:
            h = yf.Ticker(tk).history(start=START_YF, end="2026-12-09", interval="1d", auto_adjust=True, actions=False)
        except Exception as e:  # noqa: BLE001
            log[tk] = f"error {e}"
            continue
        time.sleep(0.8)
        if h is None or h.empty:
            log[tk] = "empty"
            continue
        out = _yf_frame(h, True)
        out = out[out.date < pd.Timestamp("2026-12-08")]
        out.to_parquet(p, compression="zstd")
        log[tk] = {"rows": len(out), "from": str(out.date.min().date()), "to": str(out.date.max().date())}
        print(tk, log[tk], flush=True)
    if hourly:
        for tk in H1_YF:
            p = YDIR / f"{tk}_1h.parquet"
            frames = []
            # yfinance serves 1h for the last 730 days; ask in <= 180-day windows
            end = pd.Timestamp("2026-12-08")
            st = end - pd.Timedelta(days=725)
            while st < end:
                e = min(st + pd.Timedelta(days=180), end)
                try:
                    h = yf.Ticker(tk).history(start=st.strftime("%Y-%m-%d"), end=e.strftime("%Y-%m-%d"), interval="1h",
                                              auto_adjust=True, actions=False, prepost=False)
                    if h is not None and not h.empty:
                        frames.append(_yf_frame(h, False))
                except Exception as ex:  # noqa: BLE001
                    print(tk, "1h chunk error", st, ex, flush=True)
                time.sleep(0.8)
                st = e
            if frames:
                out = pd.concat(frames).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
                out.to_parquet(p, compression="zstd")
                log[f"{tk}_1h"] = {"rows": len(out), "from": str(out.ts.min()), "to": str(out.ts.max())}
                print(tk, "1h", log[f"{tk}_1h"], flush=True)
    return log


def yahoo_daily(tk: str, raw: bool = False) -> pd.DataFrame:
    """raw=True: closes not dividend-adjusted (split-adjusted only), fetched for the ADR / DLC legs."""
    p = YDIR / f"{tk.replace('=', '_')}_1d{'raw' if raw else ''}.parquet"
    if not p.is_file():
        return pd.DataFrame()
    return pd.read_parquet(p).drop_duplicates("date").set_index("date").sort_index()


def yahoo_hourly(tk: str) -> pd.DataFrame:
    p = YDIR / f"{tk}_1h.parquet"
    return pd.read_parquet(p).set_index("ts").sort_index() if p.is_file() else pd.DataFrame()


# ------------------------------------------------------------------------------------------------------------ bybit
def _get(path: str, params: dict) -> dict:
    import requests

    if path not in ALLOWED:
        raise RuntimeError(f"{path} is not whitelisted")
    if params.get("symbol") in U.FORBIDDEN:
        raise RuntimeError("forbidden symbol")
    err = None
    for k in range(6):
        with _lock:
            gap = MIN_GAP - (time.time() - _last[0])
            if gap > 0:
                time.sleep(gap)
            _last[0] = time.time()
        try:
            r = requests.get(f"{BYBIT}{path}", params=params, timeout=25, headers={"User-Agent": "AI_Trader research"})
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


def _cat_sym(sym: str) -> tuple[str, str]:
    return ("spot", sym[5:]) if sym.startswith("SPOT_") else ("linear", sym)


def klines(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    cat, s = _cat_sym(sym)
    step = pd.Timedelta(minutes=5)
    chunks, cur = [], start
    while cur < end:
        chunks.append((cur, min(cur + step * 1000, end) - pd.Timedelta(milliseconds=1)))
        cur = cur + step * 1000

    def one(c):
        res = _get("/v5/market/kline", {"category": cat, "symbol": s, "interval": "5", "start": int(c[0].timestamp() * 1000),
                                        "end": int(c[1].timestamp() * 1000), "limit": 1000})
        return res.get("list", [])

    rows: list = []
    with ThreadPoolExecutor(max_workers=4) as ex:  # I/O bound (Bybit REST answers in 4-7 s from here); MIN_GAP caps the rate
        for part in ex.map(one, chunks):
            rows += part
    cols = ["event_ts", "open", "high", "low", "close", "volume", "turnover"]
    if not rows:
        return pd.DataFrame(columns=cols + ["known_ts"])
    d = pd.DataFrame([r[:7] for r in rows], columns=["t"] + cols[1:])
    d["event_ts"] = pd.to_datetime(d.pop("t").astype("int64"), unit="ms", utc=True)
    d = d.astype({c: "float64" for c in cols[1:]}).drop_duplicates("event_ts").sort_values("event_ts")
    d = d[(d.event_ts >= start) & (d.event_ts < end)]
    d["known_ts"] = pd.Timestamp.now(tz="UTC")
    return d[cols + ["known_ts"]].reset_index(drop=True)


def funding(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows, hi = [], end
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


def launch(sym: str) -> pd.Timestamp:
    if sym.startswith("SPOT_"):
        return FLOOR_START
    inst = PU.instruments().get(sym, {})
    lt = inst.get("launchTime")
    t = pd.to_datetime(int(lt), unit="ms", utc=True) if lt else FLOOR_START
    return max(t.floor("5min"), FLOOR_START)


def _old(sym: str) -> pd.DataFrame | None:
    for d in OLD_BYBIT:
        p = d / f"last_5m_{sym}.parquet"
        if p.is_file():
            return pd.read_parquet(p)
    return None


def fetch_bybit(symbols: tuple[str, ...] = BYBIT5) -> dict:
    BDIR.mkdir(parents=True, exist_ok=True)
    log = {}
    for sym in symbols:
        p = BDIR / f"last_5m_{sym}.parquet"
        st = launch(sym)
        old = _old(sym)
        parts = []
        if old is not None and len(old):
            # reuse the PAIRS / TSX files; fetch only what is missing before / after them
            o0, o1 = old.event_ts.min(), old.event_ts.max()
            parts.append(old)
            if o0 > st + pd.Timedelta(hours=1):
                parts.append(klines(sym, st, o0))
            if o1 < END - pd.Timedelta(minutes=10):
                parts.append(klines(sym, o1 + pd.Timedelta(minutes=5), END))
        else:
            parts.append(klines(sym, st, END))
        d = pd.concat([x for x in parts if len(x)]).drop_duplicates("event_ts").sort_values("event_ts")
        d = d[d.event_ts < END].reset_index(drop=True)
        d.to_parquet(p, compression="zstd")
        log[sym] = {"rows": len(d), "from": str(d.event_ts.min()), "to": str(d.event_ts.max())}
        print(sym, log[sym], flush=True)
        if not sym.startswith("SPOT_") and "-" not in sym:
            f = funding(sym, st - pd.Timedelta(days=1), END)
            f.to_parquet(BDIR / f"funding_{sym}.parquet", compression="zstd")
            log[f"funding_{sym}"] = len(f)
    return log


def snapshot_books(rounds: int = 3, gap: float = 20.0) -> int:
    from ai_trader.research.pairs.data import orderbook_snapshot  # noqa: F401  (format reference only)

    BDIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in range(rounds):
        with (BDIR / "book_snapshots.jsonl").open("a", encoding="utf-8") as f:
            for sym in BYBIT5:
                cat, s = _cat_sym(sym)
                try:
                    res = _get("/v5/market/orderbook", {"category": cat, "symbol": s, "limit": 50})
                except RuntimeError as e:
                    print("book", sym, e, flush=True)
                    continue
                bids = [(float(p), float(q)) for p, q in res.get("b", [])]
                asks = [(float(p), float(q)) for p, q in res.get("a", [])]
                row = {"symbol": sym, "ts": pd.Timestamp.now(tz="UTC").isoformat(), "bid": bids[0][0] if bids else None,
                       "ask": asks[0][0] if asks else None}
                if bids and asks:
                    mid = 0.5 * (bids[0][0] + asks[0][0])
                    row["mid"] = mid
                    row["spread_bp"] = (asks[0][0] - bids[0][0]) / mid * 1e4
                    row["depth_usd_10bp"] = float(sum(p * q for p, q in bids if p >= mid * 0.999) +
                                                  sum(p * q for p, q in asks if p <= mid * 1.001))
                f.write(json.dumps(row) + "\n")
                n += 1
        if r < rounds - 1:
            time.sleep(gap)
    return n


def half_spread_bp(sym: str) -> float:
    vals = []
    for d in (BDIR,) + OLD_BYBIT:
        f = d / "book_snapshots.jsonl"
        if f.is_file():
            for line in f.read_text(encoding="utf-8").splitlines():
                if f'"{sym}"' in line:
                    r = json.loads(line)
                    if r.get("symbol") == sym and r.get("spread_bp") is not None:
                        vals.append(float(r["spread_bp"]))
    return float(np.median(vals) / 2) if vals else float("nan")


def bybit5(sym: str) -> pd.DataFrame:
    p = BDIR / f"last_5m_{sym}.parquet"
    d = pd.read_parquet(p) if p.is_file() else _old(sym)
    return d.drop_duplicates("event_ts").set_index("event_ts").sort_index()


def bybit_funding(sym: str) -> pd.DataFrame:
    for d in (BDIR,) + OLD_BYBIT:
        p = d / f"funding_{sym}.parquet"
        if p.is_file():
            return pd.read_parquet(p)
    return pd.DataFrame(columns=["event_ts", "rate"])


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] != "fetch":
        print(__doc__)
        sys.exit(0)
    allp = not any(a in args for a in ("--yahoo", "--bybit", "--books"))
    out = {}
    if allp or "--yahoo" in args:
        out["yahoo"] = fetch_yahoo()
    if allp or "--bybit" in args:
        out["bybit"] = fetch_bybit()
    if allp or "--books" in args:
        out["books"] = snapshot_books()
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / "fetch_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": pd.Timestamp.now(tz="UTC").isoformat(), **out}, default=str) + "\n")
