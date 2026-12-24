"""COMPA public downloads (tiny, documented in data/raw/ext/compa/manifest.json):

- OECD 3-month interbank rates (monthly, % p.a.) via FRED fredgraph CSV (public, no key): one series per currency.
- US Treasury auction results 1979+ via api.fiscaldata.treasury.gov (public JSON, no key): auction / announcement dates,
  security type and term.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.compa.download
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3].parent
OUT = ROOT / "data" / "raw" / "ext" / "compa"
RATES = {"USD": "IR3TIB01USM156N", "AUD": "IR3TIB01AUM156N", "CAD": "IR3TIB01CAM156N", "GBP": "IR3TIB01GBM156N",
         "JPY": "IR3TIB01JPM156N", "CHF": "IR3TIB01CHM156N", "NZD": "IR3TIB01NZM156N", "MXN": "IR3TIB01MXM156N",
         "EUR": "IR3TIB01EZM156N"}
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
AUC = ("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
       "?fields=auction_date,announcemt_date,issue_date,security_type,security_term,reopening,offering_amt,cusip,inflation_index_security"
       "&filter=security_type:in:(Note,Bond)&sort=auction_date&page%5Bsize%5D=10000&page%5Bnumber%5D={p}")
UA = {"User-Agent": "research (AI_Trader COMPA; individual page reads)"}


def _get(url: str) -> bytes:
    """curl (urllib reads from fred.stlouisfed.org time out on this machine); three tries, no bypass of anything."""
    import subprocess
    for k in range(3):
        r = subprocess.run(["curl", "-s", "-f", "-m", "90", url], capture_output=True)
        if r.returncode == 0 and r.stdout:
            return r.stdout
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"downloaded_utc": pd.Timestamp.now('UTC').isoformat(), "files": {}}
    frames = []
    for ccy, sid in RATES.items():
        b = _get(FRED.format(sid=sid))
        df = pd.read_csv(io.BytesIO(b))
        df.columns = ["date", "rate"]
        df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
        df["ccy"] = ccy
        df["series_id"] = sid
        frames.append(df)
        time.sleep(1.0)
    # daily overnight rates to extend EUR / GBP after the OECD series stop (2026-01): ESTR and SONIA (FRED, public)
    for ccy, sid in (("EUR_ON", "ECBESTRVOLWGTTRMDMNRT"), ("GBP_ON", "IUDSOIA")):
        df = pd.read_csv(io.BytesIO(_get(FRED.format(sid=sid))))
        df.columns = ["date", "rate"]
        df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
        df["ccy"] = ccy
        df["series_id"] = sid
        frames.append(df)
        time.sleep(1.0)
    r = pd.concat(frames, ignore_index=True)
    r["date"] = pd.to_datetime(r["date"])
    p = OUT / "oecd_ir3m.parquet"
    r.to_parquet(p)
    man["files"][p.name] = {"source": "FRED fredgraph.csv (OECD MEI IR3TIB01*)", "series": {**RATES, "EUR_ON": "ECBESTRVOLWGTTRMDMNRT", "GBP_ON": "IUDSOIA"}, "rows": len(r)}
    rows, page = [], 1
    while True:
        js = json.loads(_get(AUC.format(p=page)))
        rows += js["data"]
        tot = js.get("meta", {}).get("total-pages", 1)
        if page >= tot:
            break
        page += 1
        time.sleep(1.0)
    a = pd.DataFrame(rows)
    p2 = OUT / "treasury_auctions.parquet"
    a.to_parquet(p2)
    man["files"][p2.name] = {"source": "api.fiscaldata.treasury.gov auctions_query (Note, Bond)", "rows": len(a)}
    for f in (p, p2):
        man["files"][f.name]["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        man["files"][f.name]["bytes"] = f.stat().st_size
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
