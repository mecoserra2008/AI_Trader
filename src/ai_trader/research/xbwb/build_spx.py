"""XBWB arm (b): daily SPX model-surface calibration from ^VIX, ^VIX3M, ^VIX6M and ^SKEW closes (yfinance), 2008-01-02 ..
2026-12-21; c = |b|/2 (default) and c = 0 (variant). Missing inputs carried <= 3 trading days, else the day is skipped.

    python -m ai_trader.research.xbwb.build_spx
"""

from __future__ import annotations

import sys
from datetime import date

import polars as pl

from ai_trader.research.xbwb import surface as S
from ai_trader.research.xbwb.build_btc import OUT
from ai_trader.research.xvb.data import yf_daily


def inputs() -> pl.DataFrame:
    spx = yf_daily("^SPX").rename({"open": "spx_o", "high": "spx_h", "low": "spx_l", "close": "spx"})
    out = spx.filter((pl.col("day") >= date(2008, 1, 2)) & (pl.col("day") <= date(2026, 12, 21)))
    for sym, nm in (("^VIX", "vix"), ("^VIX3M", "vix3m"), ("^VIX6M", "vix6m"), ("^SKEW", "skew"), ("^VIX9D", "vix9d")):
        x = yf_daily(sym).select("day", pl.col("close").alias(nm))
        out = out.join(x, on="day", how="left")
    out = out.sort("day").with_columns([pl.col(c).forward_fill(limit=3) for c in ("vix", "vix3m", "vix6m", "skew")])
    return out


def main(c_mode: str) -> None:
    x = inputs()
    rows = []
    for r in x.iter_rows(named=True):
        if any(r[c] is None for c in ("vix", "vix3m", "vix6m", "skew")):
            rows.append({"day": r["day"], "ok": False})
            continue
        c = S.calib_spx_day(r["vix"], r["vix3m"], r["vix6m"], r["skew"], c_mode)
        rows.append({"day": r["day"], **{k: v for k, v in c.items()}})
    cal = pl.DataFrame(rows, infer_schema_length=None)
    out = x.join(cal, on="day", how="left")
    out.write_parquet(OUT / f"spx_surface_{c_mode}.parquet")
    print(c_mode, out.height, out["ok"].sum(), out["clamped"].sum())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "half")
