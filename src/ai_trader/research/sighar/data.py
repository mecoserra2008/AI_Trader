"""SIGHAR data builders (frozen at the premise commit).

by1h coin frame. stresscorr.data.read_by1h (data/research/casclong/by1h, duplicate ts keep last), READAUD / STRESSCORR's filler
rule (stresscorr.data.valid_bars: bars inside runs of >= 3 filler hours or with a non-positive close removed), then DESKXR's
frozen builder deskxr.data.frame_from_bars (market_frame's price sanity; listing burn-in from the first bar ONLY when the
first by1h bar is after 2024-12-01 00:00 UTC, the file start; research.frame.enrich_bars; add_robust_vol without a symbol =
robust_bc, the house stop sigma).

Origins t: 00:00 UTC closes (modelrisk.sig.origins_1h: the first 1,000 1h rows are warm-up; only origins with a complete
gap-free RV24 window are kept, as SIGNAT). At t:
  sigma_1h  the house 1h sigma_risk_next of the row closing at t; the corrected house daily variance is 1.33 x 24 sigma_1h^2.
  har_var   the house HAR-1d variance exactly as tools.market_state._vol_block prints har_sigma_day^2 given the full 1h history
            up to t: features.vol_models.har_forecast on features.realized.daily_measures' daily RV of complete UTC days (the
            forecast made at the end of day d is for the origin t = d + 1 day); if the default fit (min 180 days) is not
            available at t, the market_state fallback har_forecast(rv, min_days=60) (flag har_short_fit); else har_unavailable
            (har_var null).
  har180    the default fit only (SIGNAT's har_series); har60 the short fit only.
  har_gk    arm: the same print rule on the daily Garman-Klass variance (daily_measures' gk, the sum of hourly GK terms).
Outcomes (run only; never read by the premise):
  rv24      modelrisk.sig.origins_1h's RV24 at t (the realised variance of the UTC day starting at t).
  r24       the day's close-to-close log return (signat.data.next24), the squared-return target arm.
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.sighar import common as C

ORIGIN_SCHEMA = {"symbol": pl.String, "ts": pl.Int64, "sigma_1h": pl.Float64, "har_var": pl.Float64, "har180": pl.Float64, "har60": pl.Float64,
                 "short_fit": pl.Boolean, "har_gk": pl.Float64}


def by_bars_frame(sym: str) -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.stresscorr.data import read_by1h, valid_bars

    raw = read_by1h(sym)
    n0 = raw.height
    if n0 == 0:
        return pl.DataFrame(), {"rows": 0}
    raw = raw.filter(pl.Series(valid_bars(raw)))
    b = raw.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                   pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                   "open", "high", "low", "close")
    first = int(raw["ts"].min()) if raw.height else None
    do_burn = bool(first is not None and first > C.ms(C.BY_FILE_START))
    info = {"rows": n0, "removed": n0 - raw.height, "first_ms": first, "burn_in": do_burn}
    return DXD.frame_from_bars(b, do_burn), info


def _print_rule(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """tools.market_state._vol_block's rule at every day: the default HAR fit, else the 60-day fit (short_fit), else NaN."""
    from ai_trader.features.vol_models import har_forecast

    f180 = har_forecast(x)
    f60 = har_forecast(x, min_days=C.HAR_SHORT)
    use60 = ~np.isfinite(f180) & np.isfinite(f60)
    pr = np.where(np.isfinite(f180), f180, np.where(use60, f60, np.nan))
    return pr, f180, f60, use60


def har_print(f: pl.DataFrame) -> pl.DataFrame:
    """Per origin t = (complete UTC day d) + 1 day: har_var (print rule), har180, har60, short_fit, har_gk."""
    from ai_trader.features.realized import daily_measures

    dm = daily_measures(f.select("event_ts", "open", "high", "low", "close"), "1h")
    if dm.height < 31:                  # market_state: daily.height >= 31, else har_unavailable
        return pl.DataFrame(schema={k: v for k, v in ORIGIN_SCHEMA.items() if k not in ("symbol", "sigma_1h")})
    pr, f180, f60, sf = _print_rule(dm["rv"].to_numpy().astype(float))
    gk, _, _, _ = _print_rule(dm["gk"].to_numpy().astype(float))
    ts = dm.select(((pl.col("date").cast(pl.Datetime("ms", "UTC")) + pl.duration(days=1)).dt.epoch("ms")).alias("ts"))["ts"]
    return pl.DataFrame({"ts": ts, "har_var": pr, "har180": f180, "har60": f60, "short_fit": sf, "har_gk": gk}).with_columns(
        [pl.col(c).fill_nan(None) for c in ("har_var", "har180", "har60", "har_gk")])


def coin_origins(sym: str, keep_outcome: bool = False, frame: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict]:
    """00:00 UTC origins of one by1h coin (or of a given house 1h frame). keep_outcome False (premise): rv24 / r24 are never
    returned; True (run): added."""
    from ai_trader.research.modelrisk import sig as MS
    from ai_trader.research.signat.data import next24

    f, info = by_bars_frame(sym) if frame is None else (frame, {})
    sch = dict(ORIGIN_SCHEMA) | ({"rv24": pl.Float64, "r24": pl.Float64} if keep_outcome else {})
    if f.height <= C.WARM_1H + 48:
        return pl.DataFrame(schema=sch), info
    o1 = MS.origins_1h(f.select("close_ts", "ret", "sigma_risk_next"))
    o1 = o1.filter(pl.col("ts") % C.DAY == 0).select("ts", "sigma_1h", *(["rv24"] if keep_outcome else []))
    h = har_print(f)
    j = o1.join(h, on="ts", how="left").with_columns(pl.col("short_fit").fill_null(False))
    if keep_outcome:
        ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        rv, r24 = next24(ts, f["ret"].to_numpy().astype(float))
        k = pl.DataFrame({"ts": ts, "rv_chk": rv, "r24": r24})
        j = j.join(k, on="ts", how="left")
        info["rv_equal"] = bool(np.allclose(j["rv24"].to_numpy(), j["rv_chk"].to_numpy(), rtol=1e-12, atol=0)) if j.height else True
        j = j.drop("rv_chk")
    del f
    j = j.with_columns(pl.lit(sym).alias("symbol"))
    return j.select(list(sch)), info


def panel_by(coins: list[str], keep_outcome: bool) -> tuple[pl.DataFrame, list[dict]]:
    """Streamed per coin (one frame in memory at a time)."""
    parts, qa = [], []
    for i, sym in enumerate(coins):
        o, info = coin_origins(sym, keep_outcome)
        parts.append(o)
        qa.append({"sym": sym, "origins": o.height, **{k: info.get(k) for k in ("rows", "removed", "first_ms", "burn_in", "rv_equal")}})
        if i % 50 == 0:
            C.log(f"by1h {i}/{len(coins)} {sym}: {o.height}")
        gc.collect()
    df = pl.concat([p for p in parts if p.height]) if any(p.height for p in parts) else pl.DataFrame(schema=parts[0].schema)
    return df.with_columns(pl.Series("seg", C.seg_of_ms(df["ts"].to_numpy(), C.SEGS_BY))), qa


# ============================================================================ universes and listing times
def by_new_coins() -> tuple[list[str], list[str], dict]:
    """(new, overlap, info): STRESSCORR / SIGAUD's crypto by1h universe (by1h minus TradFi minus SPYUSDT) minus the pegged tokens,
    split by whether a bn1h file of the same symbol exists (any of the 180 casclong bn1h files). overlap = the by1h coins with
    a bn1h file that are in DESKXR's primary Binance set (the control)."""
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.stresscorr.data import bn_universe, by_universe
    from ai_trader.research.vovrep.common import PEGGED

    uni, info = by_universe()
    bn = set(bn_universe())
    prim = set(DXD.bn_coins(primary=True))
    uni = [s for s in uni if s not in PEGGED]
    new = sorted(s for s in uni if s not in bn)
    ov = sorted(s for s in uni if s in bn and s in prim)
    return new, ov, {"universe": info, "crypto_minus_pegged": len(uni), "bn1h_files": len(bn), "new": len(new), "overlap_primary": len(ov)}


def listing_ms(symbols: list[str], first_ms: dict[str, int | None], file_start_ms: int) -> dict[str, tuple[int | None, str]]:
    """Listing time = the earlier of the venue file's first bar (first_ms) and the Bybit launch time (stoptail.common.launch_sources
    as of LAUNCH_AS_OF), VOVREP's rule. A first bar at or before the file start (file_start_ms) is not a listing: if it is the
    earlier of the two (or no launch time is known), the listing is before the file start and unknown (None, 'before_file');
    such coins are treated as old (age unknown, >= the time since the file start)."""
    from ai_trader.research.stoptail.common import launch_sources

    src = launch_sources(symbols, C.LAUNCH_AS_OF)
    out = {}
    for s in symbols:
        lt, how = src.get(s, (None, "missing"))
        fb = first_ms.get(s)
        if lt is not None and (fb is None or lt <= fb):
            out[s] = (int(lt), how)
        elif fb is not None and fb > file_start_ms:
            out[s] = (int(fb), "first_bar")
        else:
            out[s] = (None, "before_file")
    return out
