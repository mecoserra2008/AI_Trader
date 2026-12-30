"""MEC-TFSTOPSLIP-SESS panel (frozen at the premise commit). Read-only: COSTAUD's per-decision files
data/research/costaud/meas/full/{taker,stop}/<sym>.parquet (the 3 s stop-market simulation, an upper bound per STOPTAPE).

Rows (as COSTSESS's descriptive stop-leg arm, costsess.sess.stop_leg_arm): every COSTAUD stop row of a TradFi decision
(taker key cls == 'tradfi'), both sides, k in (1, 2, 4) trailing-1h sigma, with a trigger (j >= 0) and a finite slip (bp
beyond the stop level at the next usable candle plus the USD 100 walk). Trigger time t = 2026-11-07 00:00 UTC + 3 s x j
(the trigger candle's start); session = costaud.premise.session_of(t) (the comparator's; agrees with tfrisk.common.session_of
on every trigger time: premise); cash = us_cash, off = extended / closed_weekday / weekend; part = costaud.common.part_of(t)
(A < 12-01 <= B). SPYUSDT is dropped (the COSTSESS rebuild keeps it, to reproduce the comparator).

Per-perp statistic: for each perp with >= 50 rows in each of cash and off within the part and both quantiles > 0,
ln(Q_q(cash) / Q_q(off)) with polars' default quantile interpolation (nearest), q = 0.90 (primary) or 0.99 (arm).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C

MIN_N = 50
TF_CASH = ("us_cash",)
TF_OFF = ("extended", "closed_weekday", "weekend")
TF_CLOSED = ("closed_weekday", "weekend")


def taker_key() -> pl.DataFrame:
    from ai_trader.research.costaud import common as CA

    fs = sorted((CA.MEAS / "full" / "taker").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=["symbol", "i", "cls", "stype"]) for f in fs], how="diagonal_relaxed")


def stop_rows(keep_spy: bool = False) -> pl.DataFrame:
    from ai_trader.research.costaud import common as CA
    from ai_trader.research.costaud.premise import session_of

    key = taker_key().filter(pl.col("cls") == "tradfi")
    parts = []
    for f in sorted((CA.MEAS / "full" / "stop").glob("*.parquet")):
        s = pl.read_parquet(f, columns=["symbol", "i", "side", "k", "j", "slip"]).filter(pl.col("j") >= 0)
        s = s.join(key, on=["symbol", "i"], how="left").filter(pl.col("cls") == "tradfi")
        if s.height:
            parts.append(s)
    S = pl.concat(parts).filter(pl.col("slip").is_not_nan())
    if not keep_spy:
        S = S.filter(~pl.col("symbol").is_in(list(C.EXCLUDED)))
    S = S.with_columns((CA.ms(CA.DAY0) + pl.col("j").cast(pl.Int64) * CA.S3).alias("t"))
    u = np.unique(S["t"].to_numpy())
    lab = pl.DataFrame({"t": u, "sess4": [str(x) for x in session_of(u)], "part": CA.part_of(u).astype(str)})
    return S.join(lab, on="t", how="left").with_columns((pl.col("t") // C.DAY).alias("day"))


def cash_off(sess4: pl.Expr, off=TF_OFF) -> pl.Expr:
    return pl.when(sess4.is_in(list(TF_CASH))).then(pl.lit("cash")).when(sess4.is_in(list(off))).then(pl.lit("off")).otherwise(pl.lit("other"))


def perp_table(S: pl.DataFrame, q: float = 0.9, min_n: int = MIN_N, off=TF_OFF) -> pl.DataFrame:
    """Per perp: n / quantile in cash and off, and lr = ln(Q cash / Q off) (perps passing the n and > 0 filters)."""
    g = S.with_columns(cash_off(pl.col("sess4"), off).alias("co")).filter(pl.col("co") != "other")
    a = g.group_by("symbol", "co").agg(pl.len().alias("n"), pl.col("slip").quantile(q).alias("Q"))
    c = a.filter(pl.col("co") == "cash").drop("co").join(a.filter(pl.col("co") == "off").drop("co"), on="symbol", suffix="_off")
    c = c.filter((pl.col("n") >= min_n) & (pl.col("n_off") >= min_n) & (pl.col("Q") > 0) & (pl.col("Q_off") > 0))
    return c.with_columns((pl.col("Q") / pl.col("Q_off")).log().alias("lr")).sort("symbol")


def dedup(S: pl.DataFrame) -> pl.DataFrame:
    """VAR arm: one row per (symbol, side, trigger candle j): the earliest decision's row at the smallest k."""
    return S.sort("symbol", "side", "j", "i", "k").unique(["symbol", "side", "j"], keep="first", maintain_order=True)


# ----------------------------------------------------------------------------------- day-block bootstrap (arm)
def day_boot_median(S: pl.DataFrame, q: float = 0.9, min_n: int = MIN_N, reps: int = 1000, seed: int = C.SEED) -> np.ndarray:
    """VAR arm: resample UTC days with replacement (all perps share the draw) and recompute every perp's cash / off
    quantile (weighted by day multiplicity; 'nearest'-type weighted quantile) and the median ln ratio over the perps that
    pass the filters in the draw."""
    g = S.with_columns(cash_off(pl.col("sess4")).alias("co")).filter(pl.col("co") != "other")
    days = np.unique(g["day"].to_numpy())
    di = {int(d): k for k, d in enumerate(days)}
    cells = {}
    for (sym, co), x in g.group_by("symbol", "co"):
        x = x.sort("slip")
        cells[(sym, co)] = (x["slip"].to_numpy(), np.array([di[int(d)] for d in x["day"].to_numpy()]))
    syms = sorted({k[0] for k in cells if (k[0], "cash") in cells and (k[0], "off") in cells})
    rng = np.random.default_rng(seed)
    out = np.full(reps, np.nan)
    for b in range(reps):
        w = np.bincount(rng.integers(len(days), size=len(days)), minlength=len(days)).astype(float)
        lr = []
        for s in syms:
            vals = []
            for co in ("cash", "off"):
                v, d = cells[(s, co)]
                ww = w[d]
                n = ww.sum()
                if n < min_n:
                    break
                cw = np.cumsum(ww)
                vals.append(v[min(int(np.searchsorted(cw, q * n, "left")), len(v) - 1)])
            if len(vals) == 2 and vals[0] > 0 and vals[1] > 0:
                lr.append(np.log(vals[0] / vals[1]))
        if lr:
            out[b] = float(np.median(lr))
    return out
