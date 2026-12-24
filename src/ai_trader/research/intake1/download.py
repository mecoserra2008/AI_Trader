"""INTAKE1 public data download (yfinance only; small; data/raw/ext/intake1, git-ignored). Never SPY.

1h (last 730 days) and 5m (last 60 days) for the X4 ETF tiers, daily max history for their ATR. No statistics here.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "raw" / "ext" / "intake1"
ETF = ["QQQ", "IWM", "GLD", "USO", "DIA", "IVV"]
INTRADAY = {"1h": "730d", "5m": "60d"}


def fn(sym: str, iv: str) -> Path:
    return OUT / f"{sym.replace('^', 'IDX_').replace('=', '_')}_{iv}.parquet"


def _save(df: pd.DataFrame, sym: str, iv: str, man: dict) -> None:
    if sym.upper().startswith("SPY"):
        raise ValueError("SPY is never used")
    if df is None or len(df) == 0:
        man[f"{sym}|{iv}"] = {"rows": 0}
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    df = df.rename(columns={df.columns[0]: "ts"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    f = fn(sym, iv)
    df.to_parquet(f, index=False)
    man[f"{sym}|{iv}"] = {"rows": int(len(df)), "first": str(df["ts"].min()), "last": str(df["ts"].max()),
                          "bytes": f.stat().st_size, "source": "yfinance", "fetched": datetime.now(UTC).isoformat()}


def main() -> None:
    import yfinance as yf

    OUT.mkdir(parents=True, exist_ok=True)
    mf = OUT / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {}
    for iv, period in INTRADAY.items():
        for s in ETF:
            _save(yf.download(s, period=period, interval=iv, auto_adjust=False, prepost=False, progress=False, threads=False), s, iv, man)
            time.sleep(1.0)
    for s in ETF + ["^IRX", "QQQE", "VIXY", "TLT", "IEF", "EFA", "EEM", "AGG", "LQD", "SHY", "^GSPC"]:
        _save(yf.download(s, period="max", interval="1d", auto_adjust=False, progress=False, threads=False), s, "1d", man)
        time.sleep(1.0)
    mf.write_text(json.dumps(man, indent=1))
    for k, v in man.items():
        print(k, v.get("rows"), v.get("first"), v.get("last"))


if __name__ == "__main__":
    main()
