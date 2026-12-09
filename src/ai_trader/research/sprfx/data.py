"""SPRFX data: daily cash oil futures, macro factors, the WTI curve slope, and readers for the Bybit CL / BZ perps.

    python -m ai_trader.research.sprfx.data fetch     -> data/research/sprfx/raw/*.parquet

Sources (public, no keys):
  yfinance  CL=F, BZ=F (continuous front), DX-Y.NYB (DXY), ^GSPC (S&P 500), ^OVX (CBOE crude-oil vol). Never SPY / SPYUSDT.
  EIA       RCLC1 / RCLC2 (NYMEX WTI contract 1 / 2 daily settles; the series stops in 2024-04).
  FRED      DCOILBRENTEU, DCOILWTICO (spot, reference only).
Bybit perps come from the PAIRS raw store (data/research/pairs/raw/bybit, read-only here); 1 s book quotes from the spreadmm
recorder output (read-only).
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sprfx"
RAW = OUT / "raw"
PAIRS_RAW = ROOT / "data" / "research" / "pairs" / "raw" / "bybit"
REC = ROOT / "data" / "research" / "spreadmm" / "forward" / "rec"
YF = ("CL=F", "BZ=F", "DX-Y.NYB", "^GSPC", "^OVX")
FORBIDDEN = {"SPY", "SPYUSDT"}
EIA = ("RCLC1", "RCLC2")
FRED = ("DCOILBRENTEU", "DCOILWTICO")


def _name(tk: str) -> str:
    return tk.replace("=", "_").replace("^", "IX_").replace(".", "_")


def fetch_yf() -> dict:
    import yfinance as yf

    log = {}
    for tk in YF:
        assert tk not in FORBIDDEN
        h = yf.Ticker(tk).history(start="2007-01-01", interval="1d", auto_adjust=False, actions=False)
        time.sleep(1.5)
        if h is None or h.empty:
            log[tk] = "empty"
            continue
        d = h.reset_index()
        ts = pd.to_datetime(d["Date"])
        ts = ts.dt.tz_localize("America/New_York") if ts.dt.tz is None else ts
        out = pd.DataFrame({"date": pd.to_datetime(ts.dt.tz_convert("America/New_York").dt.date), "close": d.Close.astype(float)})
        out = out[out.date < pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)]  # drop the forming day
        out["known_ts"] = pd.Timestamp.now(tz="UTC")
        out.to_parquet(RAW / f"yf_{_name(tk)}.parquet")
        log[tk] = {"rows": len(out), "start": str(out.date.min().date()), "end": str(out.date.max().date())}
    return log


def _eia_parse(html: str) -> pd.Series:
    t = max(pd.read_html(io.StringIO(html)), key=len)
    rows = []
    for _, r in t.iterrows():
        w = r.iloc[0]
        if not isinstance(w, str) or " to " not in w:
            continue
        y, rest = w.split(" ", 1)
        mon = pd.Timestamp(f"{y} {rest.split(' to ')[0].replace('- ', '-').strip()}")
        for i, v in enumerate(r.iloc[1:6]):
            if pd.notna(v):
                rows.append((mon + pd.Timedelta(days=i), float(v)))
    return pd.Series(dict(rows)).sort_index()


def fetch_eia_fred() -> dict:
    import requests

    log = {}
    ua = {"User-Agent": "AI_Trader research"}
    for s in EIA:
        r = requests.get(f"https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s={s}&f=D", headers=ua, timeout=60)
        x = _eia_parse(r.text)
        pd.DataFrame({"date": x.index, "close": x.values}).to_parquet(RAW / f"eia_{s}.parquet")
        log[s] = {"rows": len(x), "start": str(x.index.min().date()), "end": str(x.index.max().date())}
        time.sleep(1.0)
    for s in FRED:
        try:  # reference only: FRED read timeouts are not fatal
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", headers=ua, timeout=90)
            d = pd.read_csv(io.StringIO(r.text))
        except Exception as e:  # noqa: BLE001
            log[s] = f"skipped: {str(e)[:80]}"
            continue
        d.columns = ["date", "close"]
        d["date"] = pd.to_datetime(d.date)
        d["close"] = pd.to_numeric(d.close, errors="coerce")
        d.dropna().to_parquet(RAW / f"fred_{s}.parquet")
        log[s] = {"rows": int(d.close.notna().sum())}
    return log


def fetch() -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    log = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "yf": fetch_yf(), "eia_fred": fetch_eia_fred()}
    (RAW / "fetch_log.json").write_text(pd.Series(log).to_json(indent=1, default_handler=str))
    return log


# ------------------------------------------------------------------------------------------------------------ readers
def daily(tk: str) -> pd.Series:
    """Daily close series indexed by date (naive)."""
    p = RAW / (f"yf_{_name(tk)}.parquet" if tk in YF else f"eia_{tk}.parquet" if tk in EIA else f"fred_{tk}.parquet")
    d = pd.read_parquet(p)
    return d.set_index(pd.to_datetime(d.date)).close.astype(float).sort_index().rename(tk)


def perp(sym: str, kind: str = "last") -> pd.DataFrame:
    return pd.read_parquet(PAIRS_RAW / f"{kind}_5m_{sym}.parquet").set_index("event_ts").sort_index()


def funding(sym: str) -> pd.Series:
    f = pd.read_parquet(PAIRS_RAW / f"funding_{sym}.parquet")
    return f.set_index("event_ts").rate.astype(float).sort_index()


def book_spreads(syms: tuple[str, ...] = ("CLUSDT", "BZUSDT")) -> dict:
    """Quoted full spread (bp of mid) and top-of-book size from the spreadmm 1 s recorder (read-only)."""
    fs = sorted(REC.glob("*/rows_*.parquet"))
    if not fs:
        return {}
    parts = []
    for f in fs:
        try:
            d = pd.read_parquet(f, columns=["t", "symbol", "bid", "ask", "bid_size", "ask_size"])
        except Exception:  # noqa: BLE001  (a file being written)
            continue
        parts.append(d[d.symbol.isin(syms)])
    d = pd.concat(parts)
    d = d[(d.bid > 0) & (d.ask > d.bid)]
    d["spr_bp"] = 1e4 * (d.ask - d.bid) / ((d.ask + d.bid) / 2)
    d["top_usd"] = np.minimum(d.bid * d.bid_size, d.ask * d.ask_size)
    out = {"files": len(fs), "start": str(pd.to_datetime(d.t.min(), unit="s")), "end": str(pd.to_datetime(d.t.max(), unit="s"))}
    for s, g in d.groupby("symbol"):
        out[s] = {"n": int(len(g)), "spread_bp_median": float(g.spr_bp.median()), "spread_bp_mean": float(g.spr_bp.mean()),
                  "spread_bp_p90": float(g.spr_bp.quantile(0.9)), "top_usd_median": float(g.top_usd.median())}
    return out


if __name__ == "__main__":
    a = sys.argv[1:] or ["fetch"]
    if a[0] == "fetch":
        print(fetch())
