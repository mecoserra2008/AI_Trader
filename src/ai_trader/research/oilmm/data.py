"""OILMM data pulls (public endpoints only) and loaders.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.oilmm.data fetch

fetch: CLUSDT ob200 + trade archives 2026-12-01..12-09 (quote-saver.bycsi.com / public.bybit.com) for the atx mm-replay;
CLUSDT / BZUSDT 1h last and index klines and funding since listing; CL=F / BZ=F hourly (yfinance, 730 d limit).
Everything goes to data/research/oilmm/ (raw archives under raw/, tables under hist/).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "data" / "research" / "oilmm"
RAW = DIR / "raw"
HIST = DIR / "hist"
OB_URL = "https://quote-saver.bycsi.com/orderbook/linear/{s}/{d}_{s}_ob200.data.zip"
TR_URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
API = "https://api.bybit.com"
REPLAY_DAYS = [(date(2026, 12, 1) + timedelta(days=i)).isoformat() for i in range(9)]
LISTED = {"CLUSDT": "2026-03-24", "BZUSDT": "2026-05-13"}


def _get(url: str, dest: Path) -> int:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest.stat().st_size


def fetch_archives(sym: str = "CLUSDT", days: list[str] = REPLAY_DAYS) -> list[dict]:
    out = []
    for d in days:
        ob = _get(OB_URL.format(s=sym, d=d), RAW / f"{d}_{sym}_ob200.data.zip")
        tr = _get(TR_URL.format(s=sym, d=d), RAW / f"{sym}{d}.csv.gz")
        out.append({"day": d, "ob_mb": round(ob / 1e6, 1), "tr_mb": round(tr / 1e6, 1)})
        print(out[-1], flush=True)
    return out


def _klines(path: str, sym: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows, end = [], end_ms
    while end > start_ms:
        js = requests.get(API + path, params={"category": "linear", "symbol": sym, "interval": interval, "start": start_ms, "end": end, "limit": 1000}, timeout=30).json()
        lst = js.get("result", {}).get("list") or []
        if not lst:
            break
        rows += lst
        oldest = min(int(x[0]) for x in lst)
        if oldest <= start_ms or len(lst) < 2:
            break
        end = oldest - 1
        time.sleep(0.12)
    df = pd.DataFrame([x[:5] for x in rows], columns=["ts", "open", "high", "low", "close"]).astype(float)
    df["ts"] = df["ts"].astype("int64")
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _funding(sym: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows, end = [], end_ms
    while end > start_ms:
        js = requests.get(API + "/v5/market/funding/history", params={"category": "linear", "symbol": sym, "startTime": start_ms, "endTime": end, "limit": 200}, timeout=30).json()
        lst = js.get("result", {}).get("list") or []
        if not lst:
            break
        rows += lst
        oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
        if oldest <= start_ms or len(lst) < 200:
            break
        end = oldest - 1
        time.sleep(0.12)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.assign(ts=df["fundingRateTimestamp"].astype("int64"), rate=df["fundingRate"].astype(float))[["ts", "rate"]]
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _ms(x: pd.Series) -> pd.Series:
    """UTC epoch milliseconds whatever the datetime unit pandas picked."""
    return ((pd.to_datetime(x, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")).astype("int64")


def fetch_hist() -> dict:
    HIST.mkdir(parents=True, exist_ok=True)
    end = int(datetime.now(UTC).timestamp() * 1000)
    info = {}
    for sym, listed in LISTED.items():
        s0 = int(datetime.fromisoformat(listed).replace(tzinfo=UTC).timestamp() * 1000)
        for kind, path in (("last", "/v5/market/kline"), ("index", "/v5/market/index-price-kline"), ("mark", "/v5/market/mark-price-kline")):
            df = _klines(path, sym, "60", s0, end)
            df.to_parquet(HIST / f"{sym}_1h_{kind}.parquet")
            info[f"{sym}_1h_{kind}"] = len(df)
        # 1m last + index over the cTrader m1 window (2026-11-16..11-29) and the replay window (12-01..12-10)
        for kind, path in (("last", "/v5/market/kline"), ("index", "/v5/market/index-price-kline")):
            w0 = int(datetime(2026, 11, 16, tzinfo=UTC).timestamp() * 1000)
            df = _klines(path, sym, "1", w0, end)
            df.to_parquet(HIST / f"{sym}_1m_{kind}.parquet")
            info[f"{sym}_1m_{kind}"] = len(df)
        f = _funding(sym, s0, end)
        f.to_parquet(HIST / f"{sym}_funding.parquet")
        info[f"{sym}_funding"] = len(f)
    import yfinance as yf

    for tk in ("CL=F", "BZ=F"):
        h = yf.Ticker(tk).history(period="730d", interval="1h", auto_adjust=False)
        h = h.reset_index().rename(columns={"Datetime": "dt"})
        h["ts"] = _ms(h["dt"])
        h[["ts", "Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower).to_parquet(HIST / f"{tk.replace('=', '')}_1h.parquet")
        info[f"{tk}_1h"] = len(h)
        d = yf.Ticker(tk).history(period="2y", interval="1d", auto_adjust=False).reset_index()
        d["ts"] = _ms(d["Date"])
        d[["ts", "Open", "High", "Low", "Close"]].rename(columns=str.lower).to_parquet(HIST / f"{tk.replace('=', '')}_1d.parquet")
    (HIST / "fetch_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(info, flush=True)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fetch", "hist", "archives"])
    a = ap.parse_args(argv)
    if a.what in ("fetch", "hist"):
        fetch_hist()
    if a.what in ("fetch", "archives"):
        fetch_archives()
    return 0


if __name__ == "__main__":
    sys.exit(main())
