"""PAPERX data: daily closes for the three Phase-2 studies (research/hypotheses_pending/PAPERX.yaml).

    uv run python -m ai_trader.research.paperx_data fetch     # yfinance daily -> data/research/paperx/raw/*.parquet
    uv run python -m ai_trader.research.paperx_data lake      # Bybit crypto perp daily bars + funding (Lake.read_asof)

Point in time: every row carries `known_ts` (16:00 New York for US listings and FX fixings, 00:00 UTC next day for
crypto). FRED series (DTB3, NASDAQCOM) are read from the macro study's revision-aware cache and joined on their
`effective_ts` (first availability), never on the observation date. Never the SPY ticker or SPYUSDT.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "research" / "paperx"
RAW = BASE / "raw"
MACRO = ROOT / "data" / "research" / "macro"
AS_OF = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})

# underlying -> Bybit perp (PX-TS universe U14)
U14 = {
    "GLD": "XAUUSDT", "SLV": "XAGUSDT", "USO": "CLUSDT", "BNO": "BZUSDT", "GDX": "GDXUSDT", "XLE": "XLEUSDT",
    "QQQ": "QQQUSDT", "IWM": "IWMUSDT", "SMH": "SMHUSDT", "TLT": "TLTUSDT", "EURUSD=X": "EURUSDUSDT",
    "JPY=X": "USDJPYUSDT", "BTC-USD": "BTCUSDT", "ETH-USD": "ETHUSDT",
}
CRYPTO = ("BTC-USD", "ETH-USD")
FX = ("EURUSD=X", "JPY=X")
NON_CRYPTO_LAKE = {"PAXGUSDT", "XAUTUSDT", "XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT"}


def fname(tk: str) -> str:
    return tk.replace("=", "").replace("-", "_").replace("^", "")


def guard(tickers) -> None:
    bad = set(tickers) & FORBIDDEN
    if bad:
        raise RuntimeError(f"forbidden ticker(s): {sorted(bad)}")


def fetch() -> dict:
    import yfinance as yf

    guard(U14)
    RAW.mkdir(parents=True, exist_ok=True)
    info = {}
    for tk in U14:
        h = yf.Ticker(tk).history(period="max", interval="1d", auto_adjust=True, actions=False)
        if h.empty:
            info[tk] = {"rows": 0}
            continue
        h = h.reset_index()
        d = pd.DataFrame({"date": pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize(), "close": h["Close"].astype(float)})
        d = d[d.close > 0].drop_duplicates("date", keep="last").sort_values("date")
        if tk in CRYPTO:
            d["known_ts"] = (d.date + pd.Timedelta(days=1)).dt.tz_localize("UTC")
        else:
            d["known_ts"] = (d.date + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        d = d[d.known_ts <= pd.Timestamp(AS_OF)]
        d["fetched_ts"] = pd.Timestamp.now(tz="UTC")
        d.to_parquet(RAW / f"{fname(tk)}.parquet", index=False)
        info[tk] = {"rows": len(d), "first": str(d.date.iloc[0].date()), "last": str(d.date.iloc[-1].date())}
        print(tk, info[tk], flush=True)
    (BASE / "fetch_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def load_closes(tickers=None) -> pd.DataFrame:
    """Wide frame of closes indexed by observation date (only rows knowable at AS_OF)."""
    tickers = list(tickers or U14)
    guard(tickers)
    out = {}
    for tk in tickers:
        d = pd.read_parquet(RAW / f"{fname(tk)}.parquet")
        d = d[pd.to_datetime(d.known_ts, utc=True) <= pd.Timestamp(AS_OF)]
        out[tk] = d.set_index("date")["close"]
    return pd.DataFrame(out).sort_index()


def fred(series: str) -> pd.Series:
    """FRED value by observation date, keeping only rows already published at AS_OF (first vintage per date)."""
    d = pd.read_parquet(MACRO / f"{series}.parquet")
    d = d[pd.to_datetime(d.effective_ts, utc=True) <= pd.Timestamp(AS_OF)].sort_values(["obs_date", "revision"])
    d = d.drop_duplicates("obs_date", keep="first")
    s = d.set_index(pd.to_datetime(d.obs_date))["value"].astype(float)
    return s


def daily_rf(idx: pd.DatetimeIndex) -> pd.Series:
    """Daily cash rate (DTB3 / 100 / 252) on the given dates. DTB3 for date t is published on t+1; using the previous
    day's published value avoids any look-ahead (ffill, then shift by one observation)."""
    r = fred("DTB3") / 100.0 / 252.0
    return r.reindex(r.index.union(idx)).ffill().shift(1).reindex(idx).fillna(0.0)


def _naive_utc(col) -> pd.DatetimeIndex:
    """polars datetime column (tz-aware or naive UTC) -> naive UTC DatetimeIndex."""
    t = pd.to_datetime(col.to_list())
    return t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t


def _naive_utc_days(col) -> pd.DatetimeIndex:
    return _naive_utc(col).normalize()


def lake_crypto() -> dict:
    """Bybit linear crypto perps: daily last-price closes and daily summed funding, both point in time at AS_OF."""
    import glob

    import polars as pl

    from ai_trader.storage.lake import Lake

    lake = Lake()
    fs = glob.glob(str(ROOT / "data/lake/bars/venue=bybit/price_type=last/freq=1d/**/*.parquet"), recursive=True)
    syms = sorted(pl.scan_parquet(fs).select("symbol").unique().collect()["symbol"].to_list())
    closes, funding = {}, {}
    for s in syms:
        if s in FORBIDDEN or s in NON_CRYPTO_LAKE or not s.endswith("USDT"):
            continue
        b = lake.bars(s, "1d", AS_OF).select("event_ts", "close_ts", "close").sort("event_ts")
        b = b.filter(pl.col("close_ts") <= AS_OF).unique("event_ts", keep="last").sort("event_ts")
        if b.height < 400:  # needs a year of history to have any live beta; short listings (incl. stock perps) dropped
            continue
        idx = _naive_utc_days(b["event_ts"])
        closes[s] = pd.Series(b["close"].cast(pl.Float64).to_numpy(), index=idx)
        f = lake.read_asof("funding", AS_OF, symbols=[s], filters={"venue": "bybit"}).select("event_ts", "rate")
        if f.height:
            f = f.unique("event_ts", keep="last").sort("event_ts")
            ft = _naive_utc(f["event_ts"])
            # a settlement at T belongs to the daily bar that contains T (bar labelled by its open date)
            funding[s] = pd.Series(f["rate"].cast(pl.Float64).to_numpy(), index=ft).groupby(ft.normalize()).sum()
    C = pd.DataFrame(closes).sort_index()
    F = pd.DataFrame(funding).reindex(C.index).fillna(0.0)
    BASE.mkdir(parents=True, exist_ok=True)
    C.to_parquet(BASE / "lake_closes.parquet")
    F.to_parquet(BASE / "lake_funding.parquet")
    print(f"lake crypto: {C.shape[1]} symbols, {C.index.min().date()} .. {C.index.max().date()}", flush=True)
    return {"symbols": list(C.columns), "first": str(C.index.min().date()), "last": str(C.index.max().date())}


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["fetch"]
    if a[0] == "fetch":
        fetch()
    elif a[0] == "lake":
        lake_crypto()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
