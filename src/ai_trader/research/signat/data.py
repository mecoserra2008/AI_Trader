"""SIGNAT data builders (frozen at the premise commit).

Per bn1h coin (DESKXR's primary set: vovrep.data.bn_symbols minus D-BN1H-QA's six filler coins), one 1h house frame from
DESKXR's frozen builder deskxr.data.bn_bars_frame (bn1h main + refresh bars after its last bar, bars opening before
2026-12-28 00:00 UTC, READAUD's filler rule, market_frame's price sanity, listing burn-in for files starting after
2021-01-01, research.frame.enrich_bars and add_robust_vol without a symbol: robust_bc, lambda 0.94, the house stop sigma).

Origins t: 00:00 UTC closes. At t:
  sigma_1h  the house 1h sigma_risk_next of the row closing at t (tools.market_state prints robust_sigma_day = sqrt(24) x this;
            MODELRISK's check market_state_day_eq_sqrt24); the house daily variance is 24 sigma_1h^2.
  sigma_1d  the NATIVE 1d sigma: the same robust_bc model (VolModel(bias_correct=True, use_weekend=False), lambda 0.94, i.e.
            the same half-life in bars, 11.2 bars) run on daily bars aggregated from the same 1h bars to 00:00 UTC days
            (complete days of 24 bars only: open of the 00:00 bar, max high, min low, close of the 23:00 bar, which closes at
            the next 00:00), through research.frame.enrich_bars and add_robust_vol without a symbol; sigma_risk_next of the
            daily row closing at t; the first 120 daily rows are warm-up (modelrisk.sig.WARM['1d'], MRA-SIG-2-QL).
  har_var   the house HAR (features.vol_models.har_forecast, expanding OLS refit every 30 days, min 180 days) on
            features.realized.daily_measures' daily RV of complete UTC days (as tools.market_state's har_sigma_day): the
            forecast made at the end of day d is the variance forecast for the origin t = d + 1 day.
Outcomes (run only; never read by the premise):
  rv24      modelrisk.sig.origins_1h's RV24 at t: the sum of the next 24 squared 1h log returns (bars closing t+1h .. t+24h on
            a gap-free grid), i.e. the realised variance of the UTC day starting at t.
  r24       the sum of the same 24 1h log returns (the day's close-to-close log return; the squared-return target arm).
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.signat import common as C

ORIGIN_SCHEMA = {"symbol": pl.String, "ts": pl.Int64, "sigma_1h": pl.Float64, "sigma_1d": pl.Float64, "har_var": pl.Float64}


def daily_bars(f: pl.DataFrame) -> pl.DataFrame:
    """Complete 00:00 UTC days (24 bars) from a 1h frame (event_ts, open, high, low, close)."""
    d = (f.sort("event_ts").with_columns(pl.col("event_ts").dt.truncate("1d").alias("day"))
         .group_by("day").agg(pl.len().alias("n"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                              pl.col("close_ts").max().alias("last_close"))
         .filter(pl.col("n") == 24).sort("day"))
    return d.select(pl.col("day").alias("event_ts"), (pl.col("day") + pl.duration(days=1)).alias("close_ts"), "open", "high", "low", "close", "last_close")


def native_frame(f: pl.DataFrame) -> pl.DataFrame:
    """Native 1d robust_bc sigma per daily close (ts = close ms), after WARM_1D warm-up rows."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    db = daily_bars(f)
    if db.height <= C.WARM_1D + 1:
        return pl.DataFrame(schema={"ts": pl.Int64, "sigma_1d": pl.Float64, "last_close_ms": pl.Int64})
    fr = add_robust_vol(enrich_bars(db.drop("last_close")).sort("event_ts"))
    fr = fr.with_columns(db.sort("event_ts")["last_close"].alias("last_close"))
    fr = fr.with_row_index("i").filter(pl.col("i") >= C.WARM_1D)
    return fr.select(pl.col("close_ts").dt.epoch("ms").alias("ts"), pl.col("sigma_risk_next").alias("sigma_1d"),
                     pl.col("last_close").dt.epoch("ms").alias("last_close_ms"))


def har_series(f: pl.DataFrame) -> pl.DataFrame:
    """House HAR variance forecast per origin t = (complete day d) + 1 day."""
    from ai_trader.features.realized import daily_measures
    from ai_trader.features.vol_models import har_forecast

    dm = daily_measures(f.select("event_ts", "open", "high", "low", "close"), "1h")
    if dm.height < 31:
        return pl.DataFrame(schema={"ts": pl.Int64, "har_var": pl.Float64})
    fc = har_forecast(dm["rv"].to_numpy())
    return dm.select(((pl.col("date").cast(pl.Datetime("ms", "UTC")) + pl.duration(days=1)).dt.epoch("ms")).alias("ts")).with_columns(
        pl.Series("har_var", fc))


def next24(ts: np.ndarray, ret: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RV24 and r24 at every row j on a gap-free grid (modelrisk.sig.origins_1h's window: bars j+1 .. j+24)."""
    n = len(ts)
    r = np.where(np.isfinite(ret), ret, np.nan)
    cs2 = np.concatenate([[0.0], np.cumsum(np.nan_to_num(r * r, nan=0.0))])
    cs1 = np.concatenate([[0.0], np.cumsum(np.nan_to_num(r, nan=0.0))])
    nn = np.concatenate([[0], np.cumsum(np.isfinite(r).astype(int))])
    rv, r24 = np.full(n, np.nan), np.full(n, np.nan)
    if n > 24:
        j = np.arange(n - 24)
        ok = (ts[j + 24] - ts[j] == 24 * C.H1) & (nn[j + 25] - nn[j + 1] == 24)
        rv[j[ok]] = (cs2[j + 25] - cs2[j + 1])[ok]
        r24[j[ok]] = (cs1[j + 25] - cs1[j + 1])[ok]
    return rv, r24


def coin_origins(sym: str, keep_outcome: bool = False, frame: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict]:
    """00:00 UTC origins of one coin with both sigmas (and HAR where available). keep_outcome False (premise): rv24 / r24 are
    never returned; True (run): rv24 and r24 added. frame: a house 1h frame built elsewhere (the later read), else DESKXR's."""
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.modelrisk import sig as MS

    f, info = DXD.bn_bars_frame(sym) if frame is None else (frame, {})
    sch = dict(ORIGIN_SCHEMA) | ({"rv24": pl.Float64, "r24": pl.Float64} if keep_outcome else {})
    if f.height <= C.WARM_1H + 48:
        return pl.DataFrame(schema=sch), info
    o1 = MS.origins_1h(f.select("close_ts", "ret", "sigma_risk_next"))            # complete-RV24 hourly origins after 1,000 rows
    o1 = o1.filter(pl.col("ts") % C.DAY == 0).select("ts", "sigma_1h", *(["rv24"] if keep_outcome else []))
    fd = native_frame(f)
    info["last_close_ok"] = bool((fd["last_close_ms"] == fd["ts"]).all()) if fd.height else True
    h = har_series(f)
    j = o1.join(fd.select("ts", "sigma_1d"), on="ts", how="inner").join(h, on="ts", how="left")
    j = j.filter(pl.col("sigma_1d").is_finite() & (pl.col("sigma_1d") > 0))
    if keep_outcome:
        ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        rv, r24 = next24(ts, f["ret"].to_numpy().astype(float))
        k = pl.DataFrame({"ts": ts, "rv_chk": rv, "r24": r24})
        j = j.join(k, on="ts", how="left")
        info["rv_equal"] = bool(np.allclose(j["rv24"].to_numpy(), j["rv_chk"].to_numpy(), rtol=1e-12, atol=0)) if j.height else True
        j = j.drop("rv_chk")
    del f
    j = j.with_columns(pl.lit(sym).alias("symbol"), pl.col("har_var").fill_nan(None))
    return j.select(list(sch)), info


def panel(coins: list[str], keep_outcome: bool) -> tuple[pl.DataFrame, list[dict]]:
    parts, qa = [], []
    for sym in coins:
        o, info = coin_origins(sym, keep_outcome)
        parts.append(o)
        qa.append({"sym": sym, "origins": o.height, **{k: info.get(k) for k in ("rows", "removed", "burn_in", "refresh", "last_close_ok", "rv_equal")}})
        C.log(f"{sym}: {o.height}")
        gc.collect()
    df = pl.concat(parts).with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("t"))
    return df.with_columns(pl.Series("era", C.era_of_ms(df["ts"].to_numpy()))), qa
