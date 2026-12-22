"""One-off snapshot of the public ^SPX option chain via yfinance (calibration check for the XBWB modelled SPX surface).
Stores expiries 60-250 DTE to data/raw/ext/spx_chain_<date>.parquet. Read-only public data; no statistics here."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime

import pandas as pd

from ai_trader.research.xvb.download import EXT


def main() -> None:
    import yfinance as yf

    t = yf.Ticker("^SPX")
    today = datetime.now(UTC).date()
    rows = []
    for e in t.options:
        dte = (date.fromisoformat(e) - today).days
        if not 60 <= dte <= 250:
            continue
        ch = t.option_chain(e)
        for cp, df in (("P", ch.puts), ("C", ch.calls)):
            df = df.copy()
            df["cp"] = cp
            df["expiry"] = e
            df["dte"] = dte
            rows.append(df)
        time.sleep(0.7)
    out = pd.concat(rows, ignore_index=True)
    out["snap_utc"] = datetime.now(UTC).isoformat()
    for c in out.columns:
        if str(out[c].dtype).startswith("datetime"):
            out[c] = out[c].astype(str)
    f = EXT / f"spx_chain_{today:%Y-%m-%d}.parquet"
    out.to_parquet(f, index=False)
    print(f, len(out), sorted(out["expiry"].unique()))


if __name__ == "__main__":
    main()
