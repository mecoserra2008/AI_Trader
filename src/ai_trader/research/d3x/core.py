"""D3X state and coin pass (frozen with the registration).

BTC state (the live fallback / proxy state): repl2.d3bn.build on Binance BTCUSDT 1m klines (filler rule, n_trades > 0 =
valid minute, the live 90-day window per UTC day, M4b self-excitation + M5 release marks, liquidation term 0: no Binance
liquidation stream). Per 5m bin b: b_ratio, b_rel (release multiplier), b_ok. BTC-elevated = b_ok and b_ratio >= THRESHOLD.

Coin pass (non-pool coin X): the same builder on X's own klines gives, per bin, the LM 5m jump y (the gate's definition,
|r / f| / sigma_bv > 4.3046), X's M4b no-excitation baseline mu (its own hour-of-day factor and spot vol), X's own state
(own_ratio, liquidation term 0; descriptive) and ok (finite z, mu > 0, finite own ratio, bin-open minute valid). Bins are
joined to BTC's state on bin_ms (inner, b_ok). The fallback's predicted intensity for X is lam = mu x b_ratio.
Liquidity tercile of a coin-month = rank of the previous calendar month's summed quote volume among the universe coins with
volume in that month (0 = least liquid third); the first month of a coin has none.
Day sums per (day, el_b, rel_on, terc) and per (day, el_b, el_own) go to data/research/d3x/coin/<sym>.parquet.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.live import gates as G
from ai_trader.research.d3x import common as C
from ai_trader.research.repl2 import common as R2
from ai_trader.research.repl2 import d3bn

THR = G.THRESHOLD


def releases() -> np.ndarray:
    return d3bn.releases_ms()


def btc_state(rel: np.ndarray, lo: int = C.SERIES_LO, hi: int = C.BN_END) -> pl.DataFrame:
    m1, _ = R2.read_klines(G.PROXY)
    p = d3bn.build(m1, rel, lo, hi, G.PROXY)
    return p.select("bin_ms", pl.col("ratio").alias("b_ratio"), pl.col("rel").alias("b_rel"), pl.col("self_rel").alias("b_self"),
                    pl.col("ok").alias("b_ok"), pl.col("mu").alias("b_mu"))


def monthly_qv(sym: str) -> pl.DataFrame:
    """Summed quote volume per UTC calendar month after the filler rule (a liquidity measure; not an outcome)."""
    d = R2.read_raw(sym)
    if d.height == 0:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "month": pl.Utf8, "qv": pl.Float64})
    mask, _ = R2.filler_mask(d["ts"].to_numpy(), d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                             d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy())
    d = d.filter(~pl.Series(mask))
    return (d.select(pl.from_epoch("ts", time_unit="ms").dt.strftime("%Y-%m").alias("month"), pl.col("quote_vol").cast(pl.Float64))
            .group_by("month").agg(pl.col("quote_vol").sum().alias("qv")).with_columns(pl.lit(sym).alias("symbol")).select("symbol", "month", "qv"))


def terciles(qv: pl.DataFrame) -> pl.DataFrame:
    """(symbol, month) -> terc in {0, 1, 2} from the PREVIOUS month's quote-volume rank (0 = bottom third)."""
    q = qv.filter(pl.col("qv") > 0).with_columns(pl.col("qv").rank("ordinal").over("month").alias("rk"), pl.len().over("month").alias("nm"))
    q = q.with_columns((((pl.col("rk") - 1) * 3) // pl.col("nm")).cast(pl.Int8).alias("terc"))
    nxt = q.with_columns(pl.col("month").str.strptime(pl.Date, "%Y-%m").dt.offset_by("1mo").dt.strftime("%Y-%m").alias("month_used"))
    return nxt.select("symbol", pl.col("month_used").alias("month"), "terc", pl.col("month").alias("rank_month"))


def coin_bins(sym: str, btc: pl.DataFrame, rel: np.ndarray, terc: pl.DataFrame | None, *, outcome: bool,
              lo: int = C.SERIES_LO, hi: int = C.BN_END) -> pl.DataFrame:
    """Per ok bin of `sym` joined to BTC's ok state. outcome=False drops the jump column before anything else (premise)."""
    m1, _ = R2.read_klines(sym)
    p = d3bn.build(m1, rel, lo, hi, sym)
    del m1
    if not outcome:
        p = p.drop("y")
    p = p.filter(pl.col("ok")).join(btc.filter(pl.col("b_ok")), on="bin_ms", how="inner")
    p = p.with_columns((pl.col("b_ratio") >= THR).alias("el_b"), (pl.col("b_rel") > 1.0).alias("rel_on"),
                       (pl.col("mu") * pl.col("b_ratio")).alias("lam_b"), (pl.col("ratio") >= THR).alias("el_own"),
                       pl.from_epoch("bin_ms", time_unit="ms").dt.strftime("%Y-%m").alias("month"))
    if terc is not None:
        p = p.join(terc.filter(pl.col("symbol") == sym).select("month", "terc"), on="month", how="left")
    else:
        p = p.with_columns(pl.lit(None, pl.Int8).alias("terc"))
    return p


def day_sums(p: pl.DataFrame, sym: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    has_y = "y" in p.columns
    ys = [pl.col("y").sum()] if has_y else []
    a = (p.group_by("day", "el_b", "rel_on", "terc").agg(pl.len().alias("n"), *ys, pl.col("mu").sum(), pl.col("lam_b").sum())
         .with_columns(pl.lit(sym).alias("symbol")).sort("day", "el_b", "rel_on", "terc"))
    b = (p.group_by("day", "el_b", "el_own").agg(pl.len().alias("n"), *ys, pl.col("mu").sum(), (pl.col("mu") * pl.col("ratio")).sum().alias("lam_own"))
         .with_columns(pl.lit(sym).alias("symbol")).sort("day", "el_b", "el_own"))
    return a, b


def as_seg_input(a: pl.DataFrame) -> pl.DataFrame:
    """Day sums in repl2.d3bn.seg_stats's shape: elevated = BTC-elevated, lam = mu x BTC ratio."""
    return a.rename({"el_b": "elevated", "lam_b": "lam"})
