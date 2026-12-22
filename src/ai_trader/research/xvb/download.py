"""XVB / XBWB public data download (user-approved for this task only, 2026-12-22).

yfinance: QQQ / NQ=F / ES=F / IVV intraday (1h: last 730 days; 5m: last 60 days), daily QQQ / ^NDX / ^SPX / IVV / ES=F /
NQ=F, and CBOE index series ^VIX9D ^VIX ^VIX3M ^VIX6M ^SKEW. Never SPY. Written to data/raw/ext (git-ignored) with a
manifest (source, interval, first / last, rows, bytes). No statistics are computed here.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
EXT = ROOT / "data" / "raw" / "ext"

INTRADAY = {"1h": ("730d", ["QQQ", "NQ=F", "ES=F", "IVV", "TQQQ", "NVDA"]), "5m": ("60d", ["QQQ", "NQ=F", "ES=F", "IVV"])}
DAILY = ["QQQ", "^NDX", "^SPX", "IVV", "ES=F", "NQ=F", "^VIX9D", "^VIX", "^VIX3M", "^VIX6M", "^SKEW", "^VVIX"]


def _fn(sym: str, iv: str) -> Path:
    return EXT / f"{sym.replace('^', 'IDX_').replace('=', '_')}_{iv}.parquet"


def _save(df: pd.DataFrame, sym: str, iv: str, man: dict) -> None:
    if sym.upper().startswith("SPY"):
        raise ValueError("SPY is never used")
    if df is None or len(df) == 0:
        man[f"{sym}|{iv}"] = {"rows": 0}
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    tcol = df.columns[0]
    df = df.rename(columns={tcol: "ts"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    f = _fn(sym, iv)
    df.to_parquet(f, index=False)
    man[f"{sym}|{iv}"] = {"rows": int(len(df)), "first": str(df["ts"].min()), "last": str(df["ts"].max()),
                          "bytes": f.stat().st_size, "file": f.name, "source": "yfinance", "fetched": datetime.now(UTC).isoformat()}


def main() -> None:
    import yfinance as yf

    EXT.mkdir(parents=True, exist_ok=True)
    mf = EXT / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {}
    for iv, (period, syms) in INTRADAY.items():
        for s in syms:
            df = yf.download(s, period=period, interval=iv, auto_adjust=False, prepost=False, progress=False, threads=False)
            _save(df, s, iv, man)
            time.sleep(1.0)
    for s in DAILY:
        df = yf.download(s, period="max", interval="1d", auto_adjust=False, progress=False, threads=False)
        _save(df, s, "1d", man)
        time.sleep(1.0)
    mf.write_text(json.dumps(man, indent=1))
    for k, v in man.items():
        print(k, v.get("rows"), v.get("first"), v.get("last"))


if __name__ == "__main__":
    main()
