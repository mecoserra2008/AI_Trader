"""Point-in-time Nasdaq-100 membership (jmccarrell/n100tickers YAML change files, MIT, copied to
data/raw/ext/ndx_membership) mapped to the STOCK SCANNER security ids (FUNDX read-only extract)."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[4]
MEM = ROOT / "data" / "raw" / "ext" / "ndx_membership"
FUNDX_RAW = ROOT / "data" / "research" / "fundx" / "raw"
# historical ticker -> current scanner ticker (renames / share-class changes; declared before any return was computed)
RENAME = {"FB": "META", "PCLN": "BKNG", "FISV": "FI", "QTRX": "QTRX", "KRFT": "KHC", "WFM": "WFM", "GOOG": "GOOG",
          "ESRX": "ESRX", "VIAB": "PARA", "DISCA": "WBD", "MYL": "VTRS", "CELG": "CELG", "LBTYA": "LBTYA",
          "TFCF": "TFCF", "FOXA": "FOXA", "SIRI": "SIRI", "MXIM": "MXIM", "JD": "JD", "NTES": "NTES"}


@lru_cache
def _year(y: int) -> dict:
    return yaml.load((MEM / f"n100-ticker-changes-{y}.yaml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # strings only (ON, NO tickers)


def members(d: date) -> frozenset:
    y = _year(d.year)
    s = set(y["tickers_on_Jan_1"])
    for k in sorted((y.get("changes") or {}).keys()):
        if date.fromisoformat(k) <= d:
            ops = y["changes"][k]
            s |= set(ops.get("union") or [])
            s -= set(ops.get("difference") or [])
    return frozenset(s)


def ticker_map() -> dict:
    secs = pl.read_parquet(FUNDX_RAW / "secs.parquet").select("security_id", "ticker", "is_active", "last_trade_date")
    m = {}
    for sid, tk in zip(secs["security_id"], secs["ticker"], strict=True):
        if tk is not None:
            m.setdefault(tk, sid)
    return m


def resolve(tk: str, tmap: dict) -> str | None:
    t2 = RENAME.get(tk, tk)
    return tmap.get(t2) or tmap.get(tk)
