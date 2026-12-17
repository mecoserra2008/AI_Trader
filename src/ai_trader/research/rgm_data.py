"""RGM data: long daily histories for the regime study (risk assets + metals up, oil down).

    uv run python -m ai_trader.research.rgm_data fetch      # yfinance daily -> data/research/rgm/raw/*.parquet
    uv run python -m ai_trader.research.rgm_data inventory  # coverage table (first / last / rows) as JSON

Two tiers (RGM registration, research/hypotheses_pending/RGM.yaml):
  * ETF tier (primary, total return via auto_adjust; roll / storage costs are inside the fund NAV):
      QQQ, IWM (equities), GLD, SLV, CPER (metals), USO, BNO (oil).
  * Futures tier (regime frequency / persistence only, front-month splice, NOT back-adjusted):
      NQ=F, ES=F, GC=F, SI=F, HG=F, CL=F, BZ=F.
  * Crypto: BTC-USD (2014-09+).
  * FRED (already cached by the macro study, read-only here): NASDAQCOM (1971+), DCOILWTICO (1986+).

Never the SPY ticker or SPYUSDT. IBKR (read-only adapter) was closed on 2026-12-17 (ports 7496/7497 closed), so it is not used.
Every stored row carries `known_ts` = the daily close (16:00 America/New_York for US listings, 00:00 UTC next day for
BTC-USD) - the first moment the close is knowable; downstream code lags positions by >= 1 further day.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "research" / "rgm"
RAW = BASE / "raw"
MACRO = ROOT / "data" / "research" / "macro"

ETF = {"QQQ": "eq", "IWM": "eq", "GLD": "met", "SLV": "met", "CPER": "met", "USO": "oil", "BNO": "oil"}
FUT = {"NQ=F": "eq", "ES=F": "eq", "GC=F": "met", "SI=F": "met", "HG=F": "met", "CL=F": "oil", "BZ=F": "oil"}
CRYPTO = {"BTC-USD": "crypto"}
FRED = {"NASDAQCOM": "eq", "DCOILWTICO": "oil"}
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})


def _fname(tk: str) -> str:
    return tk.replace("=", "").replace("-", "_").replace("^", "")


def fetch() -> dict:
    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    info = {}
    for tk in list(ETF) + list(FUT) + list(CRYPTO):
        if tk in FORBIDDEN:
            raise RuntimeError("forbidden ticker")
        adj = tk in ETF or tk in CRYPTO
        h = yf.Ticker(tk).history(period="max", interval="1d", auto_adjust=adj, actions=False)
        if h.empty:
            info[tk] = {"rows": 0}
            continue
        h = h.reset_index()
        d = pd.DataFrame({"date": pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize(),
                          "close": h["Close"].astype(float)})
        d = d[d.close > 0].drop_duplicates("date", keep="last").sort_values("date")
        if tk in CRYPTO:
            d["known_ts"] = (d.date + pd.Timedelta(days=1)).dt.tz_localize("UTC")
        else:
            d["known_ts"] = (d.date + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        d["fetched_ts"] = pd.Timestamp.now(tz="UTC")
        d.to_parquet(RAW / f"{_fname(tk)}.parquet", index=False)
        info[tk] = {"rows": len(d), "first": str(d.date.iloc[0].date()), "last": str(d.date.iloc[-1].date()),
                    "adjusted": adj}
        print(tk, info[tk], flush=True)
    (RAW.parent / "fetch_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def load_raw(tk: str) -> pd.Series:
    """Daily close series indexed by date (naive, the listing's local trade date)."""
    d = pd.read_parquet(RAW / f"{_fname(tk)}.parquet")
    return d.set_index("date")["close"].rename(tk)


def load_fred(sid: str) -> pd.Series:
    """FRED series by observation date, first-release values only (revision 0), as cached by the macro study."""
    d = pd.read_parquet(MACRO / f"{sid}.parquet")
    if "revision" in d:
        d = d[d.revision == 0]
    s = d.set_index(pd.to_datetime(d.obs_date))["value"].astype(float).dropna()
    return s[s > 0].rename(sid)


def panel(tier: str = "etf") -> pd.DataFrame:
    """Wide close panel on the union of trade dates (no forward fill here; callers decide)."""
    names = {"etf": list(ETF), "fut": list(FUT), "crypto": list(CRYPTO)}[tier]
    return pd.concat([load_raw(t) for t in names], axis=1).sort_index()


def inventory() -> dict:
    out = {}
    for tk in list(ETF) + list(FUT) + list(CRYPTO):
        p = RAW / f"{_fname(tk)}.parquet"
        if p.exists():
            s = load_raw(tk)
            out[tk] = {"rows": len(s), "first": str(s.index[0].date()), "last": str(s.index[-1].date())}
    for sid in FRED:
        if (MACRO / f"{sid}.parquet").exists():
            s = load_fred(sid)
            out[sid] = {"rows": len(s), "first": str(s.index[0].date()), "last": str(s.index[-1].date()), "src": "FRED"}
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "inventory"
    if cmd == "fetch":
        fetch()
    print(json.dumps(inventory(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
