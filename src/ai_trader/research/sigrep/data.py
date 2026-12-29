"""SIGREP frames, built the way the live paths and the source studies build theirs.

Binance (RULELIVE's cache, rulelive.frames): bars with event_ts = hour open, close_ts = known_ts = event_ts + bar length;
market_frame's price-sanity filter and listing burn-in; research.frame.enrich_bars and add_robust_vol without a symbol
(robust_bc = sigma_risk_next, the stop sigma in force: D-RL-RULE-3); 4h bars only from four complete cached hours.
Lake (Bybit last, Binance ETHUSDT, Deribit perps): research.frame.market_frame(sym, freq, as_of, venue=...) (the live
constructor; Bybit at the fixed BYBIT_AS_OF).
"""

from __future__ import annotations

from datetime import datetime

import polars as pl

from ai_trader.research.sigrep import common as C


def bn_1h(sym: str) -> pl.DataFrame:
    """Binance 1h market frame (enrich_bars + add_robust_vol), no labels."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.rulelive import frames as RF

    b = RF.bn_1h_raw(sym)
    if b.height < 200:
        return pl.DataFrame()
    return add_robust_vol(enrich_bars(b))


def bn_4h(sym: str) -> pl.DataFrame:
    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.research.rulelive import frames as RF

    h = RF.read_cache_1h(sym)
    if h.height == 0:
        return pl.DataFrame()
    b = RF._sanity_burn(RF._bars(RF.agg_4h(h), C.H4))
    if b.height < 200:
        return pl.DataFrame()
    return add_robust_vol(enrich_bars(b)).sort("event_ts")


def lake(sym: str, freq: str, venue: str = "bybit", as_of: datetime | None = None) -> pl.DataFrame:
    from ai_trader.research.frame import market_frame

    f = market_frame(sym, freq, as_of or C.BYBIT_AS_OF, funding=False, oi=False, venue=venue)
    return f if f.height >= 200 else pl.DataFrame()


def labelled(f: pl.DataFrame, hours: float) -> pl.DataFrame:
    from ai_trader.research.regimes import label

    return label(f, hours) if f.height >= 200 else pl.DataFrame()


def lake_4h_from_1h(sym: str, as_of: datetime | None = None) -> pl.DataFrame:
    """4h frame aggregated from four complete lake 1h bars (premise D-SIGREP-P: the lake's 4h series of most TradFi perps
    starts only in 2026-11). Same price sanity / burn-in as market_frame (applied to the 1h bars first), enrich_bars,
    add_robust_vol without a symbol (robust_bc)."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars
    from ai_trader.storage.lake import Lake

    b = Lake().bars(sym, "1h", as_of or C.BYBIT_AS_OF).select("event_ts", "open", "high", "low", "close", "volume", "turnover")
    b = b.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                 & (pl.col("low") <= pl.min_horizontal("open", "close")))
    if b.height == 0:
        return pl.DataFrame()
    from datetime import timedelta

    from ai_trader.core.config import load

    rs = load().settings["research"]
    first = b["event_ts"].min()
    days = rs["burn_in_days_new"] if first.year >= rs["burn_in_new_listing_year"] else rs["burn_in_days"]
    b = b.filter(pl.col("event_ts") >= first + timedelta(days=days))
    t = pl.col("event_ts").dt.epoch("ms")
    g = (b.with_columns((t // C.H4 * C.H4).alias("t4")).group_by("t4", maintain_order=True)
         .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.col("volume").sum(),
              pl.col("turnover").sum(), pl.len().alias("nh"))
         .filter(pl.col("nh") == 4).sort("t4"))
    DT = pl.Datetime("ms", "UTC")
    f = g.select(pl.col("t4").cast(DT).dt.cast_time_unit("us").alias("event_ts"), (pl.col("t4") + C.H4).cast(DT).dt.cast_time_unit("us").alias("close_ts"),
                 (pl.col("t4") + C.H4).cast(DT).dt.cast_time_unit("us").alias("known_ts"), "open", "high", "low", "close", "volume", "turnover")
    if f.height < 200:
        return pl.DataFrame()
    return add_robust_vol(enrich_bars(f)).sort("event_ts")
