"""WKMM data: Bybit TradFi-perp universe and 1 m weekend klines (public endpoints only, no keys).

    uv run python -m ai_trader.research.wkmm_data universe        -> data/research/wkmm/universe.csv
    uv run python -m ai_trader.research.wkmm_data klines [--workers 4] [--symbols ...]
        1 m last-price klines over each weekend window (Thu/Fri 12:00 UTC before the underlying's last close to
        Mon/Tue 16:00 UTC after its next cash open) -> data/research/wkmm/k1m/<SYM>.parquet (resumable per weekend).

Universe: every Bybit linear USDT perp with symbolType stock / ETF / commodity / forex, plus the gold tokens PAXGUSDT and
XAUTUSDT (crypto perps on a TradFi underlying). Anything containing "SPY" is refused at every entry point.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import threading
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from ai_trader.research.tradfi_session_study import NYSE_HOLIDAYS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmm"
K1M = OUT / "k1m"
API = "https://api.bybit.com"
GOLD_TOKENS = ("PAXGUSDT", "XAUTUSDT")
FIRST_FRIDAY = date(2026, 3, 13)        # XAU / XAG listed 2026-03-09: first full weekend
LAST_FRIDAY = date(2026, 12, 11)        # the current weekend (partial until it ends)
MIN_WEEKEND_TURNOVER = 100_000.0        # USD, Saturday 2026-12-12 24 h turnover (a weekend day): analysis universe floor
MAX_SPREAD_BP = 25.0


def refuse_spy(symbols) -> list[str]:
    out = [s for s in symbols if "SPY" not in s.upper()]
    return out


_TLS = threading.local()


def _session() -> requests.Session:
    if not hasattr(_TLS, "s"):
        _TLS.s = requests.Session()   # keep-alive: a fresh TLS handshake costs ~3 s on this link
    return _TLS.s


def _get(path: str, params: dict) -> dict:
    for attempt in range(6):
        try:
            js = _session().get(API + path, params=params, timeout=30).json()
            if js.get("retCode") == 0:
                return js["result"]
            time.sleep(1 + 2 * attempt)
        except Exception:  # noqa: BLE001
            time.sleep(1 + attempt)
    raise RuntimeError(f"failed {path} {params}")


def instruments() -> pd.DataFrame:
    rows, cur = [], ""
    while True:
        r = _get("/v5/market/instruments-info", {"category": "linear", "limit": 1000, "cursor": cur})
        rows += r["list"]
        cur = r.get("nextPageCursor")
        if not cur:
            break
    keep = []
    for i in rows:
        st = i.get("symbolType") or ""
        if st in ("stock", "ETF", "commodity", "forex") or i["symbol"] in GOLD_TOKENS:
            keep.append({"symbol": i["symbol"], "symbolType": st or "gold_token", "region": i.get("marketRegion") or "",
                         "underlying": i.get("underlyingTicker") or "", "launch_ms": int(i["launchTime"]),
                         "tick": float(i["priceFilter"]["tickSize"]), "qty_step": float(i["lotSizeFilter"]["qtyStep"]),
                         "min_qty": float(i["lotSizeFilter"]["minOrderQty"]),
                         "min_notional": float(i["lotSizeFilter"].get("minNotionalValue") or 5.0)})
    df = pd.DataFrame(keep)
    return df[df.symbol.isin(refuse_spy(df.symbol))].reset_index(drop=True)


def asset_class(row) -> str:
    """Coarse class used throughout WKMM (frozen 2026-12-12 before any statistic)."""
    s, st = row["symbol"], row["symbolType"]
    if st == "commodity":
        return "oil" if s in ("CLUSDT", "BZUSDT") else "metal"
    if st == "gold_token":
        return "metal_token"
    if st == "forex":
        return "fx"
    if row.get("region") in ("KR", "HK", "CN"):
        return "asia_equity"
    if st == "ETF":
        return "etf"
    return "us_stock"


def build_universe() -> pd.DataFrame:
    ins = instruments()
    tk = pd.DataFrame(_get("/v5/market/tickers", {"category": "linear"})["list"])
    tk = tk[["symbol", "turnover24h", "lastPrice", "bid1Price", "ask1Price", "fundingRate"]]
    for c in ("turnover24h", "lastPrice", "bid1Price", "ask1Price", "fundingRate"):
        tk[c] = pd.to_numeric(tk[c], errors="coerce")
    d = ins.merge(tk, on="symbol", how="left")
    eq = ROOT / "data" / "research" / "eq" / "universe.csv"
    if eq.is_file():
        u = pd.read_csv(eq, usecols=["symbol", "bucket", "sector", "subsector", "etf_group"])
        d = d.merge(u, on="symbol", how="left")
    d["spread_bp_now"] = (d.ask1Price - d.bid1Price) / ((d.ask1Price + d.bid1Price) / 2) * 1e4
    d["tick_bp"] = d.tick / d.lastPrice * 1e4
    d["aclass"] = d.apply(asset_class, axis=1)
    d["analysis"] = ((d.turnover24h >= MIN_WEEKEND_TURNOVER) | d.symbolType.isin(["commodity", "forex", "gold_token"])) & (
        d.spread_bp_now <= MAX_SPREAD_BP)
    d["snapshot_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "universe.csv", index=False)
    return d


# ---------------------------------------------------------------- weekend windows

def fridays(first: date = FIRST_FRIDAY, last: date = LAST_FRIDAY) -> list[date]:
    out, d = [], first
    while d <= last:
        out.append(d)
        d += timedelta(days=7)
    return out


def download_window(fri: date, start_hour: int = 12) -> tuple[datetime, datetime]:
    """Thu 12:00 UTC if Friday is an NYSE holiday else Fri 12:00 UTC, to Tue 16:00 UTC if Monday is a holiday else Mon.
    Asian equities (close 06:30-08:00 UTC) use start_hour 0."""
    hol = NYSE_HOLIDAYS[fri.year]
    start_day = fri - timedelta(days=1) if fri in hol else fri
    mon = fri + timedelta(days=3)
    end_day = mon + timedelta(days=1) if mon in NYSE_HOLIDAYS.get(mon.year, frozenset()) else mon
    return (datetime(start_day.year, start_day.month, start_day.day, start_hour, tzinfo=UTC),
            datetime(end_day.year, end_day.month, end_day.day, 16, tzinfo=UTC))


def klines_1m(sym: str, start: datetime, end: datetime) -> pd.DataFrame:
    assert "SPY" not in sym.upper()
    s_ms, e_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    rows, cur_end = [], e_ms
    while cur_end > s_ms:
        r = _get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": "1", "start": s_ms, "end": cur_end,
                                      "limit": 1000})
        lst = r.get("list") or []
        if not lst:
            break
        rows += lst
        oldest = min(int(x[0]) for x in lst)
        if oldest <= s_ms or len(lst) < 1000:
            break
        cur_end = oldest - 1
    if not rows:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v", "to"])
    df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "to"]).astype(float)
    df["t"] = pd.to_datetime(df.t.astype("int64"), unit="ms", utc=True)
    df = df.drop_duplicates("t").sort_values("t")
    return df[(df.t >= start) & (df.t < end)].reset_index(drop=True)


def fetch_symbol(sym: str, launch: datetime, now: datetime, start_hour: int = 12) -> str:
    K1M.mkdir(parents=True, exist_ok=True)
    path = K1M / f"{sym}.parquet"
    have = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
    done = set(have["fri"].unique()) if len(have) else set()
    parts = [have] if len(have) else []
    for fri in fridays():
        start, end = download_window(fri, start_hour)
        if end <= launch + timedelta(days=2):
            continue
        key = fri.isoformat()
        partial = end > now
        if key in done and not partial:
            continue
        df = klines_1m(sym, max(start, launch), min(end, now))
        if not len(df):
            continue
        df["fri"] = key
        df["complete"] = not partial
        if key in done:
            parts = [p[p.fri != key] for p in parts]
        parts.append(df)
    if parts:
        out = pd.concat(parts, ignore_index=True).sort_values("t")
        out.to_parquet(path, index=False)
        return f"{sym}: {out.fri.nunique()} weekends, {len(out)} bars"
    return f"{sym}: no data"


def fetch_all(symbols: list[str] | None = None, workers: int = 4) -> None:
    u = pd.read_csv(OUT / "universe.csv")
    u = u[u.analysis] if symbols is None else u[u.symbol.isin(symbols)]
    u = u.assign(_pri=~u.symbolType.isin(["commodity", "forex", "gold_token"])).sort_values(["_pri", "spread_bp_now"])
    syms = refuse_spy(u.symbol)   # commodities / FX / gold first, then the tightest books
    launch = dict(zip(u.symbol, pd.to_datetime(u.launch_ms, unit="ms", utc=True), strict=False))
    hour0 = {s: (0 if r in ("KR", "HK", "CN") else 12) for s, r in zip(u.symbol, u.region.fillna(""), strict=False)}
    now = datetime.now(UTC)
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_symbol, s, launch[s].to_pydatetime(), now, hour0[s]): s for s in syms}
        for f in cf.as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{futs[f]}: ERROR {e}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["universe", "klines"])
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "universe":
        d = build_universe()
        print(f"{len(d)} tradfi perps, {int(d.analysis.sum())} in the analysis universe")
    else:
        fetch_all(refuse_spy(a.symbols) if a.symbols else None, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
