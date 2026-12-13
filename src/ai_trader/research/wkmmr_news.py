"""WKMMR news-toxicity inputs (block WKMMR, FN / FNrev): SENT daily features, point in time.

    uv run python -m ai_trader.research.wkmmr_news refresh   -> data/research/wkmmr/sent/features_{market,issuer}.parquet

History uses data/research/sent (the registered SENT features, last day 2026-12-06). Forward weekends need later GDELT
days, so `refresh` re-runs the read-only SENT builder (ai_trader.research.sent.gdelt.build, write=False: it reads the
STOCK SCANNER parquet lake with SENT's own readers and never writes there) and saves the result under
data/research/wkmmr/sent/. A GDELT day d is usable from d+1 00:00 UTC (`known_ts`).
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmr"
SENT_HIST = ROOT / "data" / "research" / "sent"
SENT_FWD = OUT / "sent"
TICKERS = ["TSLA", "NVDA", "MSTR", "COIN", "CRWV", "MU", "SNDK", "GOOGL", "AAPL", "INTC", "IREN", "CORZ", "HOOD", "MARA",
           "CRCL", "AMD", "AVGO", "META", "MSFT", "ORCL"]


def refresh() -> dict:
    from ai_trader.research.sent import gdelt
    res = gdelt.build(write=False)
    SENT_FWD.mkdir(parents=True, exist_ok=True)
    res["market"].to_parquet(SENT_FWD / "features_market.parquet", index=False)
    res["issuer"].to_parquet(SENT_FWD / "features_issuer.parquet", index=False)
    meta = dict(res["meta"])
    # consistency with the registered SENT file on the overlap (descriptive)
    old = pd.read_parquet(SENT_HIST / "features_market.parquet")
    new = res["market"]
    m = old.merge(new, on="date", suffixes=("_old", "_new"))
    d = (m.gri_GLOBAL_old - m.gri_GLOBAL_new).abs()
    meta["overlap_days"] = int(len(m))
    meta["gri_max_abs_diff"] = float(d.max()) if len(d) else None
    (SENT_FWD / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return {"last": meta["last"], "overlap_days": meta["overlap_days"], "gri_max_abs_diff": meta["gri_max_abs_diff"]}


def _load(kind: str) -> pd.DataFrame:
    old = pd.read_parquet(SENT_HIST / f"features_{kind}.parquet")
    f = SENT_FWD / f"features_{kind}.parquet"
    if f.is_file():
        new = pd.read_parquet(f)
        last_old = old.date.max()
        old = pd.concat([old, new[new.date > last_old]], ignore_index=True)
    old["date"] = pd.to_datetime(old["date"]).dt.date
    return old


_C: dict = {}


def market() -> pd.Series:
    if "m" not in _C:
        _C["m"] = _load("market").set_index("date")["gri_GLOBAL"]
    return _C["m"]


def issuer() -> pd.DataFrame:
    if "i" not in _C:
        d = _load("issuer")
        d["score"] = np.fmax(d["att_z"], d["tone_surp"].abs())
        _C["i"] = d.set_index(["ticker", "date"])["score"]
    return _C["i"]


def ticker_of(sym: str) -> str | None:
    t = sym[:-4] if sym.endswith("USDT") else sym
    return t if t in TICKERS else None


def days_known(fri: date, at: str) -> list[date]:
    """GDELT days usable at decision `at` ('ws' = Fri 20:00 ET, i.e. Sat 00:00/01:00 UTC; 't1' = Sun 00:00 UTC)."""
    thu, fr, sat = fri - timedelta(days=1), fri, fri + timedelta(days=1)
    return [thu, fr] if at == "ws" else [sat]


def _max(vals) -> float:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(max(v)) if v else np.nan


def gri_max(fri: date, at: str) -> float:
    s = market()
    return _max([s.get(d) for d in days_known(fri, at)])


def asset_score(sym: str, fri: date, at: str) -> float:
    t = ticker_of(sym)
    if t is None:
        return np.nan
    s = issuer()
    return _max([s.get((t, d)) for d in days_known(fri, at)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refresh"])
    ap.parse_args(argv)
    print(json.dumps(refresh(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
