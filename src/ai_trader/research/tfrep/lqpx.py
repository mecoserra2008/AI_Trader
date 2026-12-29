"""REP-LQPX-TF: are TradFi liquidation prints bankruptcy prices too (median offset beyond 20 bp of the 3 s mid on each side)?

FROZEN CODE (LIQCOST, src/ai_trader/research/liqcost/, frozen at a305ced): its per-print units file px_units.parquet (every
deduplicated lake print 11-08 .. 12-28, SPYUSDT refused, joined to COSTAUD's c3 3 s candles by data.px_join_day) and its
statistic run.lqpx (per part and side: the median of the conservative offset o, UTC-day bootstrap of the median, B 2,000,
the LIQCOST seeds; analytic companion stoptape.common.analytic_q_p on the share beyond the threshold against one half).
run.lqpx runs unmodified; only its module-level `pl.read_parquet` is shimmed to keep the TradFi rows, and its `save` is
captured (LIQCOST's outputs are never written).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C


class _TFPolars:
    """polars with read_parquet filtered to a symbol list (everything else delegated)."""

    def __init__(self, symbols):
        self._syms = list(symbols)

    def __getattr__(self, name):
        return getattr(pl, name)

    def read_parquet(self, *a, **kw):
        return pl.read_parquet(*a, **kw).filter(pl.col("symbol").is_in(self._syms))


def run_lqpx(symbols=None) -> dict:
    """liqcost.run.lqpx on all prints (symbols None) or on the given symbols; its save captured."""
    from ai_trader.research.liqcost import common as LCc
    from ai_trader.research.liqcost import run as LR

    cap = {}
    saved = (LR.pl, LCc.save)
    if symbols is not None:
        LR.pl = _TFPolars(symbols)
    LCc.save = lambda name, obj: cap.setdefault(name, obj)
    try:
        out = LR.lqpx()
    finally:
        LR.pl, LCc.save = saved
    return out


def units_tf() -> pl.DataFrame:
    from ai_trader.research.liqcost import common as LCc
    from ai_trader.research.liqcost import data as LD

    return pl.read_parquet(LCc.OUT / LD.PXF).filter(pl.col("symbol").is_in(list(C.TF_ALL)))


def leverage_map() -> dict[str, float]:
    from ai_trader.research.tfrisk import common as T

    d = T.instruments()
    return dict(zip(d["symbol"].to_list(), [float(x) if x is not None else float("nan") for x in d["max_leverage"].to_list()], strict=True))


def descriptive(X: pl.DataFrame) -> dict:
    """By symbol (>= 50 prints per side-part), by max_leverage group, by class; implied bankruptcy distance 1e4 ln(1 - 1 /
    L) (long) for reference; prints inside the candle's traded range."""
    lev = leverage_map()
    X = X.filter(pl.col("o").is_finite()).with_columns(
        pl.col("symbol").replace_strict(lev, default=None, return_dtype=pl.Float64).alias("lev"),
        pl.when(pl.col("symbol").is_in(list(C.COMMODITY))).then(pl.lit("commodity"))
        .when(pl.col("symbol").is_in(list(C.FOREX))).then(pl.lit("forex")).otherwise(pl.lit("stock_etf")).alias("cls"))
    out = {}
    for p in ("A", "B"):
        for sd in ("long", "short"):
            g = X.filter((pl.col("part") == p) & (pl.col("side") == sd))
            ps = g.group_by("symbol").agg(pl.len().alias("n"), pl.col("o").median().alias("med"), pl.col("lev").first()).filter(pl.col("n") >= 50).sort("symbol")
            thr = -20.0 if sd == "long" else 20.0
            bl = g.group_by("lev").agg(pl.len().alias("n"), pl.col("o").median().alias("med")).sort("lev")
            bc = g.group_by("cls").agg(pl.len().alias("n"), pl.col("o").median().alias("med")).sort("cls")
            ht = g.filter(pl.col("has_trade"))
            out[f"{p}_{sd}"] = {
                "n": g.height, "per_symbol": ps.to_dicts(),
                "share_symbols_beyond_20": float(((ps["med"] < thr) if sd == "long" else (ps["med"] > thr)).mean()) if ps.height else None,
                "by_max_leverage": [{**r, "bankruptcy_bp_1_over_L": (1e4 * float(np.log(1 - 1 / r["lev"])) * (1 if sd == "long" else -1))
                                     if r["lev"] and r["lev"] > 1 else None} for r in bl.to_dicts()],
                "by_class": bc.to_dicts(), "share_in_traded_range": float(ht["in_range"].mean()) if ht.height else None,
                "quantiles": {str(q): float(g["o"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if g.height else None}
    return out
