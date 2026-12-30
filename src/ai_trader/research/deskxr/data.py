"""DESKXR data builders (frozen at the premise commit).

REP-MRASIG-BN panel. Per bn1h coin (vovrep.data.bn_symbols: the 180 casclong files minus the five pegged tokens; primary also
minus D-BN1H-QA's six filler coins): vovrep.data.bn_bars(sym, screen=True) = the main file plus refresh bars after its last
bar (the refresh supersedes, D-BN1H-QA: equal on every common hour), bars opening before 2026-12-28 00:00 UTC, bars inside
runs of >= 3 filler hours (qv 0 and O = H = L = C) or with a non-positive close removed (READAUD / STRESSCORR's rule). Then
the market_frame code path without the lake read: price sanity (market_frame's filter), listing burn-in (settings
burn_in_days / burn_in_days_new by the first bar's year) only when the first bn1h bar is after 2021-01-01 00:00 UTC (earlier
coins start with the file, not their listing), research.frame.enrich_bars, research.frame.add_robust_vol without a symbol
(robust_bc, the spec in force). Origins: modelrisk.sig.origins_1h (frozen, MRA-SIG-2's code): the first 1,000 1h rows are
warm-up, RV24 = the next 24 squared 1h log returns on a gap-free grid, y = RV24 / (24 sigma_1h^2).

Bybit arm ('same code'): the lake's Bybit LAST 1h bars of universe L as of 2026-12-29 00:00 UTC through the same builder with
market_frame's burn-in (first lake bar). The premise checks it equals market_frame's sigma_risk_next.

AUD-STOPGAP-XR rows: er_fund.parquet stop exits (why == 'stop'); era by entry time (the ideation's counts); slip = side x
(stop - exit) / stop in bp (the walk fills a gap at the 1h open, else at the stop); cluster = the exit's UTC week (exit_ms //
WEEK, the same epoch-week convention as PKTAUD's entry week).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.deskxr import common as C


# ============================================================================ frames
def price_sanity(bars: pl.DataFrame) -> pl.DataFrame:
    """research.frame.market_frame's filter (data audit 2026-11-07)."""
    return bars.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                       & (pl.col("low") <= pl.min_horizontal("open", "close")))


def burn_in(bars: pl.DataFrame) -> pl.DataFrame:
    """market_frame's listing burn-in from the first bar."""
    from ai_trader.core.config import load

    if bars.height == 0:
        return bars
    rs = load().settings["research"]
    first = bars["event_ts"].min()
    days = rs["burn_in_days_new"] if first.year >= rs["burn_in_new_listing_year"] else rs["burn_in_days"]
    return bars.filter(pl.col("event_ts") >= first + timedelta(days=days))


def frame_from_bars(bars: pl.DataFrame, do_burn: bool) -> pl.DataFrame:
    """market_frame's code path on given bars (event_ts, close_ts, open, high, low, close): sanity, burn-in, enrich, robust_bc."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    b = price_sanity(bars.sort("event_ts"))
    if do_burn:
        b = burn_in(b)
    if b.height == 0:
        return b
    return add_robust_vol(enrich_bars(b))


def bn_bars_frame(sym: str) -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.vovrep import data as VD

    raw, info = VD.bn_bars(sym, screen=True)
    b = raw.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                   pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                   "open", "high", "low", "close")
    first = int(raw["ts"].min()) if raw.height else None
    do_burn = bool(first is not None and first > C.ms(C.BN_FILE_START))
    info["burn_in"] = do_burn
    return frame_from_bars(b, do_burn), info


def bybit_bars(sym: str, as_of: datetime = C.READ_AS_OF) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    return Lake().bars(sym, "1h", as_of, venue="bybit").select("event_ts", "close_ts", "open", "high", "low", "close")


def bybit_frame(sym: str, as_of: datetime = C.READ_AS_OF) -> pl.DataFrame:
    return frame_from_bars(bybit_bars(sym, as_of), True)


def origins(f: pl.DataFrame, sym: str) -> pl.DataFrame:
    """modelrisk.sig.origins_1h on a frame (close_ts, ret, sigma_risk_next); symbol added."""
    from ai_trader.research.modelrisk import sig as S

    if f.height <= 1000:
        return pl.DataFrame(schema={"symbol": pl.String, "ts": pl.Int64, "t": pl.Datetime("ms", "UTC"), "hour": pl.Int8,
                                    "sigma_1h": pl.Float64, "rv24": pl.Float64, "y_rb": pl.Float64})
    o = S.origins_1h(f.select("close_ts", "ret", "sigma_risk_next"))
    return o.with_columns(pl.lit(sym).alias("symbol")).select("symbol", "ts", "t", pl.col("hour").cast(pl.Int8), "sigma_1h", "rv24", "y_rb")


def bn_coins(primary: bool = True) -> list[str]:
    from ai_trader.research.vovrep import data as VD

    s = VD.bn_symbols()
    return [x for x in s if not (primary and x in C.FILLER_COINS)]


def bn_panel(coins: list[str], keep_y: bool) -> tuple[pl.DataFrame, list[dict]]:
    """Origins of every coin. keep_y False (premise): only symbol, ts, t, hour, sigma_1h (RV24 and y dropped unread); keep_y
    True (run): symbol, t, hour, y_rb."""
    parts, qa = [], []
    for sym in coins:
        f, info = bn_bars_frame(sym)
        o = origins(f, sym)
        del f
        cols = ["symbol", "t", "hour", "y_rb"] if keep_y else ["symbol", "ts", "t", "hour", "sigma_1h"]
        parts.append(o.select(cols))
        qa.append({"sym": sym, "origins": o.height, "rows": info.get("rows"), "removed": info.get("removed"), "burn_in": info.get("burn_in"),
                   "refresh": info.get("refresh")})
        C.log(f"bn {sym}: {o.height}")
    return pl.concat(parts), qa


def by_panel(coins, keep_y: bool, as_of: datetime = C.READ_AS_OF) -> pl.DataFrame:
    parts = []
    for sym in coins:
        o = origins(bybit_frame(sym, as_of), sym)
        o = o.filter(pl.col("t") <= as_of - timedelta(hours=24))
        parts.append(o.select(["symbol", "t", "hour", "y_rb"] if keep_y else ["symbol", "ts", "t", "hour", "sigma_1h"]))
        C.log(f"by {sym}: {o.height}")
    return pl.concat(parts)


def seg(df: pl.DataFrame, lo: datetime, hi: datetime | None) -> pl.DataFrame:
    x = df.filter(pl.col("t") >= lo)
    return x if hi is None else x.filter(pl.col("t") < hi)


# ============================================================================ AUD-STOPGAP-XR
def era_of(entry_ms: np.ndarray) -> np.ndarray:
    out = np.full(len(entry_ms), "pre", dtype=object)
    for k, (lo, hi) in C.ERAS.items():
        out[(entry_ms >= C.ms(lo)) & (entry_ms < C.ms(hi))] = k
    out[(entry_ms >= C.ms(C.HO[0])) & (entry_ms < C.ms(C.HO[1]))] = "HO"
    return out


def stop_rows(d: pl.DataFrame | None = None) -> pl.DataFrame:
    """Stop exits with era, exit week and the 1h-bar slip beyond the stop (bp)."""
    d = pl.read_parquet(C.ER_FUND) if d is None else d
    s = d.filter(pl.col("why") == "stop")
    em = s["entry_ms"].to_numpy().astype(np.int64)
    slip = C.gap_slip_bp(s["side"].to_numpy(), s["stop"].to_numpy(), s["exit"].to_numpy())
    return s.with_columns(pl.Series("era", era_of(em).astype(str)), pl.Series("slip_bp", slip),
                          (pl.col("exit_ms") // C.WEEK).alias("xweek"))
