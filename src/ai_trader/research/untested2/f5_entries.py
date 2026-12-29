"""H-F5 decision list: entries of the stress harness's 4h units on the Tier-A perps of universe L (UNTESTED-2 batch 2).

Writes data/research/untested2/f5_entries.parquet (symbol, decision time = entry_ts, side, unit). Entries only; no outcome.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.f5_entries
"""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from ai_trader.research import stress as S
from ai_trader.research.untested2.common import OUT, guard

AS_OF = datetime(2026, 12, 29, 3, 0, tzinfo=UTC)
START = datetime(2026, 11, 7, tzinfo=UTC)
END = datetime(2026, 12, 29, tzinfo=UTC)
TIER_A_L = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT", "UNIUSDT",
            "LINKUSDT", "BNBUSDT", "AAVEUSDT")
UNITS_4H = ("trend_4h", "geo_struct", "geo_pivot_bo", "geo_flag_bo", "zoo_ensemble")


def build() -> pl.DataFrame:
    U = S.units()
    rows = []
    for sym in TIER_A_L:
        ctx = S.load_ctx(sym, AS_OF, need_rb=False)
        if ctx is None:
            continue
        for n in UNITS_4H:
            tr = S.run_unit(ctx, U[n], S.base_params(n))
            t = S.annotate(tr, ctx, n, "base")
            if t.height:
                rows.append(t.select("symbol", "entry_ts", "side", "unit"))
    df = pl.concat(rows).filter((pl.col("entry_ts") >= START) & (pl.col("entry_ts") < END))
    df = df.group_by(["symbol", "entry_ts", "side"]).agg(pl.col("unit").sort().str.join("+")).sort(["entry_ts", "symbol"])
    df.write_parquet(guard(OUT / "f5_entries.parquet"))
    return df


if __name__ == "__main__":
    d = build()
    print(d.height, d.group_by("unit").len().sort("len", descending=True).head(10).rows(), d["entry_ts"].min(), d["entry_ts"].max())
