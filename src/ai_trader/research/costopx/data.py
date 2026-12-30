"""COSTOPX data: the frozen co-stop rows (Binance REP-CORRST-BN rows, Bybit H-AUD-CORR rows), their per-origin aggregates,
the per-coin block tables of TRT-COSTOP-XR (VOVREP's bn_daily controls), the Bybit near-fixed coin set, and the trend trades
and BTC stress clock of D-COSTOP-CAP.

Per-origin aggregates (killfut.costop.ratio_boot's arithmetic): rows with stress_corr not null; cn / dn = co_stops / btc_down_hours
summed over the non-btc_beta coins, cb / db over the btc_beta coins that are not 'unknown'.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C

BN_ROWS = C.R / "stresscorr" / "rep_rows.parquet"
BY_ROWS = C.R / "gateaud" / "corr_rows.parquet"
BN_DAILY = C.R / "vovrep" / "bn_daily.parquet"
ER_FUND = C.R / "v1ccost" / "er_fund.parquet"
PEGGED = ("PAXGUSDT", "XAUTUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT")   # = xregcry.common.PEGGED (gold / dollar tokens)


def rows(venue: str, crypto_only: bool = True) -> pl.DataFrame:
    """The frozen rows; crypto_only drops the pegged tokens (PAXG from 2025-02 and XAUT from 2025-05 sit in H-AUD-CORR's Bybit rows
    as non-btc_beta coins). Every registered COSTOPX statistic uses crypto_only=True; the parents' full rows are an arm and RB-1."""
    df = pl.read_parquet(BN_ROWS if venue == "bn" else BY_ROWS)
    return df.filter(~pl.col("symbol").is_in(list(PEGGED))) if crypto_only else df


def per_origin(df: pl.DataFrame, lo: int | None = None, hi: int | None = None, symbols: list[str] | None = None) -> dict:
    """Per-origin co-stop sums (origins sorted): o, cn, dn, cb, db, and the coin counts per class."""
    q = df.filter(pl.col("stress_corr").is_not_null())
    if lo is not None:
        q = q.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi))
    if symbols is not None:
        q = q.filter(pl.col("symbol").is_in(symbols))
    nb = q.filter(~pl.col("btc_beta")).group_by("origin").agg(pl.col("co_stops").sum().alias("c"), pl.col("btc_down_hours").sum().alias("d"),
                                                             pl.len().alias("k"))
    bb = q.filter(pl.col("btc_beta") & ~pl.col("unknown")).group_by("origin").agg(pl.col("co_stops").sum().alias("c"),
                                                                                  pl.col("btc_down_hours").sum().alias("d"), pl.len().alias("k"))
    j = nb.join(bb, on="origin", how="full", suffix="_b", coalesce=True).fill_null(0).sort("origin")
    return {"o": j["origin"].to_numpy().astype(np.int64), "cn": j["c"].to_numpy().astype(float), "dn": j["d"].to_numpy().astype(float),
            "cb": j["c_b"].to_numpy().astype(float), "db": j["d_b"].to_numpy().astype(float), "kn": j["k"].to_numpy(), "kb": j["k_b"].to_numpy()}


def agg_arrays(A: dict) -> tuple:
    return A["o"], A["cn"], A["dn"], A["cb"], A["db"]


def bybit_fixed_set(df: pl.DataFrame | None = None) -> list[str]:
    """REP-COSTOP-L's near-fixed coin set: the crypto symbols (pegged tokens out) with a scored row (stress_corr not null) in
    H-AUD-CORR's HO origins."""
    x = rows("by", crypto_only=True) if df is None else df.filter(~pl.col("symbol").is_in(list(PEGGED)))
    q = x.filter((pl.col("origin") >= C.BY_HO[0]) & (pl.col("origin") < C.BY_HO[1]) & pl.col("stress_corr").is_not_null())
    return sorted(q["symbol"].unique().to_list())


# ------------------------------------------------------------------------------------------------ TRT-COSTOP-XR
def coin_block(df: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per coin over origins in [lo, hi): scored origins (stress_corr not null and not unknown), summed co-stops and BTC down hours,
    the co-stop rate (sum co_stops / sum btc_down_hours), the window share (share of scored origins with >= 1 co-stop; arm), the
    btc_beta share and the mean all-hour 720 h correlation, and the outcome span [first origin, last origin + 720 h)."""
    q = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & pl.col("stress_corr").is_not_null() & ~pl.col("unknown"))
    return q.group_by("symbol").agg(pl.len().alias("n_orig"), pl.col("co_stops").sum().alias("co"), pl.col("btc_down_hours").sum().alias("down"),
                                     (pl.col("co_stops") > 0).mean().alias("win_share"), pl.col("btc_beta").cast(pl.Float64).mean().alias("beta_share"),
                                     pl.col("corr").mean().alias("mean_corr"), pl.col("origin").min().alias("o0"), pl.col("origin").max().alias("o1")
                                     ).with_columns((pl.col("co") / pl.col("down")).alias("rate")).sort("symbol")


def daily_controls(span: pl.DataFrame) -> pl.DataFrame:
    """VOVREP's bn_daily (SIGAUD's daily table on bn1h): per coin, mean ln s1 over full days and ln mean daily quote volume over
    days with t in [o0, o1 + 720 h)."""
    d = pl.read_parquet(BN_DAILY, columns=["sym", "t", "s1", "full", "qv"]).rename({"sym": "symbol"})
    j = d.join(span.select("symbol", "o0", "o1"), on="symbol", how="inner").filter((pl.col("t") >= pl.col("o0")) & (pl.col("t") < pl.col("o1") + C.W_OUT))
    return j.group_by("symbol").agg(pl.col("s1").filter(pl.col("full") & (pl.col("s1") > 0)).log().mean().alias("lsig"),
                                     pl.col("qv").mean().alias("qv_mean"), pl.len().alias("n_days")).with_columns(
        pl.when(pl.col("qv_mean") > 0).then(pl.col("qv_mean").log()).otherwise(None).alias("lturn"))


def trt_table(df: pl.DataFrame, row: str) -> pl.DataFrame:
    """Units of one TRT-COSTOP-XR row: coins with >= the row's scored-origin floors in both blocks, >= 100 BTC down hours in each,
    a positive co-stop count in block 1 or 2 not required, finite controls (lsig, lturn) in both blocks."""
    (a0, a1), (b0, b1) = C.TRT_R1 if row == "R1" else C.TRT_R2
    m1, m2 = C.TRT_MIN_ORIG[row]
    out = []
    for k, (lo, hi), mn in ((1, (a0, a1), m1), (2, (b0, b1), m2)):
        cb = coin_block(df, lo, hi).filter((pl.col("n_orig") >= mn) & (pl.col("down") >= C.TRT_MIN_DOWN))
        ctl = daily_controls(cb)
        x = cb.join(ctl, on="symbol", how="left")
        out.append(x.rename({c: f"{c}_{k}" for c in x.columns if c != "symbol"}))
    j = out[0].join(out[1], on="symbol", how="inner")
    fin = pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_finite() for c in ("lsig_1", "lturn_1", "lsig_2", "lturn_2", "rate_1", "rate_2",
                                                                                        "mean_corr_1", "mean_corr_2")])
    return j.filter(fin).sort("symbol")


CONTROLS = ("lsig", "lturn", "beta_share", "mean_corr")         # registered (premise decides; see premise_e)
CONTROLS_SPEC = ("lsig", "lturn", "beta_share")                  # the ideation's exact controls (arm)


def trt_xy(t: pl.DataFrame, y: str = "rate", controls=CONTROLS) -> tuple:
    g1, g2 = t[f"{y}_1"].to_numpy().astype(float), t[f"{y}_2"].to_numpy().astype(float)
    X1 = np.column_stack([t[f"{c}_1"].to_numpy().astype(float) for c in controls])
    X2 = np.column_stack([t[f"{c}_2"].to_numpy().astype(float) for c in controls])
    return g1, X1, g2, X2


# ------------------------------------------------------------------------------------------------ D-COSTOP-CAP
def er_fund() -> pl.DataFrame:
    return pl.read_parquet(ER_FUND, columns=["symbol", "sleeve", "spec", "side", "entry_ms", "exit_ms", "R", "seg", "tier"])


def btc_stress_hours() -> tuple[np.ndarray, np.ndarray]:
    """H-AUD-CORR's stress clock on the lake's Bybit BTCUSDT 1h (stresscorr.data.lake_btc_returns + stress_from_returns): grid
    hour opens and flags."""
    from ai_trader.research.stresscorr import data as SD

    ts, r = SD.lake_btc_returns()
    return ts, SD.stress_from_returns(r)
