"""RULELIVE frames: Binance 1h / 4h market frames from the cache, Bybit frames from the lake, built the way the live paths
and the evidence code build theirs.

Binance (the cache, bncache.py): bars with event_ts = hour open, close_ts = known_ts = event_ts + bar length; the
market_frame price-sanity filter and listing burn-in (settings research.burn_in_*); research.frame.enrich_bars and
add_robust_vol without a symbol (robust_bc, the stop sigma in force for every evidence study and for the live stop before
the gated D1 switch); regimes.label(frame, 1.0) on 1h and regimes.label(frame, 4.0) on 4h. 4h bars need all four cached
hours. 4h OI is the cached last sum_open_interest known at the 4h close.

Bybit: research.frame.market_frame(sym, '1h' / '4h', BYBIT_AS_OF) (the live constructor), label at 1.0 / 4.0.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.rulelive import common as C

DT = pl.Datetime("ms", "UTC")


def _bars(h: pl.DataFrame, bar_ms: int) -> pl.DataFrame:
    return h.select(pl.col("ts").cast(DT).alias("event_ts"), (pl.col("ts") + bar_ms).cast(DT).alias("close_ts"),
                    (pl.col("ts") + bar_ms).cast(DT).alias("known_ts"), "open", "high", "low", "close", "volume",
                    pl.col("quote_vol").alias("turnover"))


def _sanity_burn(b: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.core.config import load

    b = b.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                 & (pl.col("low") <= pl.min_horizontal("open", "close")))
    if b.height:
        rs = load().settings["research"]
        first = b["event_ts"].min()
        days = rs["burn_in_days_new"] if first.year >= rs["burn_in_new_listing_year"] else rs["burn_in_days"]
        b = b.filter(pl.col("event_ts") >= first + timedelta(days=days))
    return b


def read_cache_1h(sym: str) -> pl.DataFrame:
    p = C.BN / f"{sym}.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


def bn_1h_raw(sym: str) -> pl.DataFrame:
    """Cached 1h bars (sanity + burn-in), datetime columns, no enrichment."""
    h = read_cache_1h(sym)
    if h.height == 0:
        return pl.DataFrame()
    return _sanity_burn(_bars(h, C.H1))


def agg_4h(h: pl.DataFrame) -> pl.DataFrame:
    """4h bars from cached 1h rows (ts = hour open ms): a 4h bar needs its four hours."""
    g = (h.with_columns((pl.col("ts") // C.H4 * C.H4).alias("t4"))
         .group_by("t4", maintain_order=True)
         .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.col("volume").sum(),
              pl.col("quote_vol").sum(), pl.len().alias("nh"))
         .filter(pl.col("nh") == 4).drop("nh").rename({"t4": "ts"}).sort("ts"))
    return g


def enrich_label(b: pl.DataFrame, hours: float) -> pl.DataFrame:
    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.regimes import label

    if b.height < 200:
        return pl.DataFrame()
    f = enrich_bars(b)
    f = add_robust_vol(f)
    return label(f, hours)


def bn_frame_1h(sym: str) -> pl.DataFrame:
    b = bn_1h_raw(sym)
    return enrich_label(b, 1.0) if b.height else b


def bn_frame_4h(sym: str, oi: bool = True) -> pl.DataFrame:
    h = read_cache_1h(sym)
    if h.height == 0:
        return pl.DataFrame()
    b = _sanity_burn(_bars(agg_4h(h), C.H4))
    f = enrich_label(b, 4.0)
    if f.height == 0:
        return f
    if oi:
        p = C.BN / f"{sym}_oi4h.parquet"
        if p.exists():
            o = pl.read_parquet(p).select(pl.col("close_ms").cast(DT).alias("close_ts"), pl.col("oi").alias("open_interest"))
            f = f.join(o, on="close_ts", how="left")
        else:
            f = f.with_columns(pl.lit(None, dtype=pl.Float64).alias("open_interest"))
    return f.sort("event_ts")


def bybit_frame(sym: str, freq: str, oi: bool = False) -> pl.DataFrame:
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    f = market_frame(sym, freq, C.BYBIT_AS_OF, funding=False, oi=oi)
    if f.height < 200:
        return pl.DataFrame()
    return label(f, 1.0 if freq == "1h" else 4.0)


def path_1h(f1: pl.DataFrame) -> dict:
    """The 1h trade path dict post_cascade_study.walk reads."""
    return {"ts": f1["event_ts"].dt.epoch("ms").to_numpy(), "o": f1["open"].to_numpy(), "h": f1["high"].to_numpy(),
            "l": f1["low"].to_numpy(), "c": f1["close"].to_numpy()}


def sigma4_at(f4: pl.DataFrame, close_ms: np.ndarray) -> np.ndarray:
    """4h sigma_risk_next of the last 4h bar whose close is <= each time (the stop unit of post_cascade's geometry)."""
    c4 = f4["close_ts"].dt.epoch("ms").to_numpy()
    s4 = f4["sigma_risk_next"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    j = np.searchsorted(c4, np.asarray(close_ms, np.int64), side="right") - 1
    return np.where(j >= 0, s4[np.clip(j, 0, None)], np.nan)
