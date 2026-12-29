"""SESSIG panels (frozen at the premise commit). Read-only: lake bars (Lake.read_asof via tfrisk.dchecks.lake_bars).

1h panel (per symbol, per 1h LAST bar with event_ts < END): ts (bar open, ms), open / high / low / close, sig = the house 1h
stop sigma known at the bar open (tfrisk.dchecks.house_sigma_series: market_frame's sanity filter and listing burn-in,
robust_bc; sig of bar t = sig_next of the previous surviving bar, exactly TFRISK's tfsess_symbol), ses_open =
session_of(bar open) (the placement instant of an origin at that open), ses_mid = session_of(bar midpoint) (TFRISK's bar
class), mark open / high / low / close (lake mark 1h bars at the same open, where they exist).

4h panel (per symbol): the exact 4h LAST series = lake 4h bars, plus 4h bars aggregated from complete 1h quartets on the
UTC 4h grid where the lake has no 4h bar (D-TF-4HBUILD: 0 / 17,020 mismatches where both exist); sig4 = the house robust_bc
on that series (market_frame's filters and burn-in from its first bar); sig4_lake = the in-force path on lake 4h bars only
(NaN where the lake has none); cash_min = minutes of the bar in us_cash (5-minute grid of session_of)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C


def _lake(sym: str, freq: str, price_type: str, read_as_of: int, end: int) -> pl.DataFrame:
    from ai_trader.research.tfrisk.dchecks import lake_bars

    b = lake_bars([sym], freq, read_as_of, price_type=price_type)
    if b.height == 0:
        return b
    return b.filter(pl.col("event_ts") < datetime.fromtimestamp(end / 1000, UTC)).sort("event_ts")


def _house(b: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.research.tfrisk.dchecks import burn_days_for, house_sigma_series

    if b.height == 0:
        return pl.DataFrame()
    return house_sigma_series(b, burn_days_for(b["event_ts"].min().year))


def panel_1h(sym: str, read_as_of: int = C.READ_AS_OF, end: int = C.END, mark: bool = True) -> pl.DataFrame:
    b = _lake(sym, "1h", "last", read_as_of, end)
    hs = _house(b)
    if hs.height < 2:
        return pl.DataFrame()
    t = hs["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    sig = np.r_[np.nan, hs["sig_next"].to_numpy().astype(float)[:-1]]
    df = pl.DataFrame({"symbol": [sym] * len(t), "ts": t,
                       "open": hs["open"].to_numpy().astype(float), "high": hs["high"].to_numpy().astype(float),
                       "low": hs["low"].to_numpy().astype(float), "close": hs["close"].to_numpy().astype(float), "sig": sig,
                       "ses_open": C.session_of(t).astype(str), "ses_mid": C.session_of(t + 30 * C.MIN).astype(str),
                       "day": t // C.DAY})
    if mark:
        m = _lake(sym, "1h", "mark", read_as_of, end)
        if m.height:
            m = m.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("open").alias("m_open"), pl.col("high").alias("m_high"),
                         pl.col("low").alias("m_low"), pl.col("close").alias("m_close")).unique("ts", keep="last")
            df = df.join(m, on="ts", how="left")
        else:
            df = df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in ("m_open", "m_high", "m_low", "m_close")])
    return df.sort("ts")


def cash_minutes(open_ms: np.ndarray, hours: int = 4) -> np.ndarray:
    """Minutes of [open, open + hours) in us_cash, on a 5-minute grid (session_of at each 5-minute midpoint)."""
    open_ms = np.asarray(open_ms, np.int64)
    steps = hours * 12
    grid = (open_ms[:, None] + (np.arange(steps) * 5 + 2.5) * C.MIN).astype(np.int64)
    ses = C.session_of(grid.ravel()).reshape(grid.shape)
    return (ses == "us_cash").sum(axis=1) * 5


def agg_4h(b1: pl.DataFrame) -> pl.DataFrame:
    """Complete 1h quartets on the UTC 4h grid -> 4h OHLC (open of the first, max high, min low, close of the last)."""
    if b1.height == 0:
        return b1
    x = b1.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).with_columns((pl.col("t") // (4 * C.H1) * (4 * C.H1)).alias("g"))
    a = x.sort("t").group_by("g").agg(pl.len().alias("n"), pl.col("t").min().alias("t0"), pl.col("t").max().alias("t1"),
                                      pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                                      pl.col("known_ts").max())
    a = a.filter((pl.col("n") == 4) & (pl.col("t0") == pl.col("g")) & (pl.col("t1") == pl.col("g") + 3 * C.H1))
    return a.select(pl.from_epoch(pl.col("g"), time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"), "open", "high", "low",
                    "close", "known_ts").sort("event_ts")


def panel_4h(sym: str, read_as_of: int = C.READ_AS_OF, end: int = C.END) -> pl.DataFrame:
    b1 = _lake(sym, "1h", "last", read_as_of, end)
    b4 = _lake(sym, "4h", "last", read_as_of, end)
    q = agg_4h(b1)
    if b4.height:
        b4 = b4.with_columns(pl.col("event_ts").dt.cast_time_unit("ms").dt.convert_time_zone("UTC"))
        q = q.with_columns(pl.col("event_ts").dt.cast_time_unit("ms").dt.convert_time_zone("UTC"))
        have = set(b4["event_ts"].dt.epoch("ms").to_list())
        q = q.filter(~pl.col("event_ts").dt.epoch("ms").is_in(list(have)))
        cols = ["event_ts", "open", "high", "low", "close", "known_ts"]
        u = pl.concat([b4.select(cols), q.select(cols).with_columns(pl.col("known_ts").cast(b4["known_ts"].dtype))]).sort("event_ts")
    else:
        u = q
    hs = _house(u)
    if hs.height < 2:
        return pl.DataFrame()
    t = hs["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    sig = np.r_[np.nan, hs["sig_next"].to_numpy().astype(float)[:-1]]
    df = pl.DataFrame({"symbol": [sym] * len(t), "ts": t, "open": hs["open"].to_numpy().astype(float),
                       "close": hs["close"].to_numpy().astype(float), "sig4": sig, "cash_min": cash_minutes(t), "day": t // C.DAY})
    hl = _house(b4) if b4.height else pl.DataFrame()
    if hl.height >= 2:
        tl = hl["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        sl = np.r_[np.nan, hl["sig_next"].to_numpy().astype(float)[:-1]]
        df = df.join(pl.DataFrame({"ts": tl, "sig4_lake": sl}), on="ts", how="left")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("sig4_lake"))
    return df.sort("ts")


# ======================================================================================== week reopen (MEC-TFWKND-GAP)
def reopen_flags(ts: np.ndarray) -> dict[str, np.ndarray]:
    """Per 1h bar open: monday_0400 (Monday 04:00 ET bar on an NYSE trading Monday: the week's extended-session reopen),
    holiday_0400 (04:00 ET bar of an NYSE trading day whose previous weekday was an NYSE closure: the post-holiday reopen,
    incl. the Tuesday after a Monday holiday), sunday_1800 (Sunday 18:00 ET bar: the commodity week reopen, the first bar
    after session_of's weekend), week (ISO year * 100 + ISO week of the New York date: the cluster)."""
    from datetime import timedelta

    from ai_trader.research.janrep.common import HOLIDAYS

    n = len(ts)
    mon = np.zeros(n, bool)
    hol = np.zeros(n, bool)
    sun = np.zeros(n, bool)
    wk = np.zeros(n, np.int64)
    for i, t in enumerate(np.asarray(ts, np.int64)):
        d = datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(C_NY())
        iy, iw, wd = d.isocalendar()
        wk[i] = iy * 100 + iw
        if d.minute != 0:
            continue
        day = d.date()
        if d.hour == 4 and wd <= 5 and day.isoformat() not in HOLIDAYS:
            if wd == 1:
                mon[i] = True
            else:
                prev = day - timedelta(days=1)
                if prev.isoweekday() <= 5 and prev.isoformat() in HOLIDAYS:
                    hol[i] = True
        if d.hour == 18 and wd == 7:
            sun[i] = True
    return {"monday_0400": mon, "holiday_0400": hol, "sunday_1800": sun, "week": wk}


def C_NY():
    from ai_trader.research.janrep.common import NY

    return NY


# ================================================================================================= panel cache
def universe() -> list[str]:
    """TradFi symbols (instruments at READ_AS_OF, SPYUSDT excluded) that have lake 1h LAST bars; frozen in
    premise_counts.json once counted."""
    if C.exists("universe.json"):
        return list(C.load("universe.json")["universe"])
    tf = C.tradfi_types()
    u = [s for s in sorted(tf) if _lake(s, "1h", "last", C.READ_AS_OF, C.END).height]
    C.save("universe.json", {"universe": u, "note": "TradFi instruments at READ_AS_OF with lake 1h LAST bars (event_ts < END); SPYUSDT excluded"})
    return u


def all_1h(rebuild: bool = False) -> pl.DataFrame:
    """1h panels of the universe (cached at data/research/sessig/panel_1h.parquet; deterministic at the data cut)."""
    p = C.OUT / "panel_1h.parquet"
    if p.exists() and not rebuild:
        return pl.read_parquet(p)
    tf = C.tradfi_types()
    parts = [x for x in (panel_1h(s) for s in universe()) if x.height]
    df = pl.concat(parts, how="diagonal_relaxed").with_columns(pl.col("symbol").map_elements(lambda s: C.arm_of(s, tf), return_dtype=pl.Utf8).alias("arm"))
    df.write_parquet(C.guard(p))
    return df


def all_4h(rebuild: bool = False) -> pl.DataFrame:
    p = C.OUT / "panel_4h.parquet"
    if p.exists() and not rebuild:
        return pl.read_parquet(p)
    tf = C.tradfi_types()
    parts = [x for x in (panel_4h(s) for s in universe()) if x.height]
    df = pl.concat(parts, how="diagonal_relaxed").with_columns(pl.col("symbol").map_elements(lambda s: C.arm_of(s, tf), return_dtype=pl.Utf8).alias("arm"))
    df.write_parquet(C.guard(p))
    return df
