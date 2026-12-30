"""TFSESSX panels (frozen at the premise commit). Read-only: data/raw/ext/*_1h.parquet, TFTRAIT's bars_screen.parquet.

FUTURES 1h (ES_F, NQ_F; yfinance continuous front month, bars on :00 UTC) -- D-EXT1H-QA rules, fixed before any statistic:
  * partial bars dropped: a bar whose open + 1 h is after the fetch time (manifest.json);
  * the 17:00 ET bar (inside the CME 17:00-18:00 break; 10 stray low-volume prints per instrument) and off-grid bars (minute
    != 0: yfinance re-aligns the six early-close sessions to :30) are removed;
  * defect bars: a bar opening 60 min after the previous bar whose open is more than DEFECT_GAP (0.25 %) from the previous
    close (continuous trading: the 99th percentile is 0.07 %; above 0.25 % the series alternates between two contracts or
    carries a bad print);
  * excluded Globex trade dates (trade date = ET date of bar open + 6 h): every quarterly expiry week (Mon-Fri of the third-
    Friday week of Mar / Jun / Sep / Dec: roll splices and contract interleaving), every trade date holding a defect bar, and
    every NYSE early-close date; their bars are removed from the series;
  * back-adjustment: the close-to-close return of the first kept bar after a removed block is replaced by its own ln(C / O),
    i.e. the series is back-adjusted across every removed block (no roll splice or defect enters the sigma); real market gaps
    (the 17:00-18:00 break, weekends, holidays) keep their close-to-close return, as a desk series would;
  * house sigma: tfrisk.dchecks.house_sigma_series on the adjusted series (market_frame's sanity filter, listing burn-in
    burn_days_for(2024) = 30 days from the first bar, robust_bc); sigma of bar b = sig_next of the previous kept row (TFRISK);
  * target return r = ln(C / O) of the bar (TFRISK's); session = session_of(bar midpoint) with the 2024-2026 NYSE calendar;
  * scored bar: finite r and sigma > 0, not the first bar after a removed block.
4h FUTURES: complete 1h quartets of the adjusted series on the UTC 4h grid (sessig.data.agg_4h's rule), each 4h sigma input
  re-linked to the close of the 1h bar before the quartet (link4h; arms: the quartets as is, and exchange-style partial
  candles agg4h_partial); 4h house sigma =
  house_sigma_series on that 4h series; cash_min = minutes of the bar in us_cash on a 5-minute grid (sessig.data.cash_minutes'
  rule with the 2024-2026 calendar); r4 = ln(C / O).
ETF 1h (IVV, QQQ, NVDA, TQQQ; cash hours only, bars on :30 ET, the 15:30 bar is 30 min): partial bars dropped; per NYSE trading
  day the open bar (09:30) and the hour bars; r_open = ln(close of the 09:30 bar / close of the previous NYSE trading day's last
  bar) (the named proxy of the gap-inclusive first cash hour, PS-1(b)); hour returns close to close within the day; house
  sigma = house_sigma_series on the raw ETF bar series (close to close, so the 09:30 bar's sigma input includes the gap).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

DEFECT_GAP = 0.0025


# ============================================================================================================ raw reads
def raw(name: str) -> pl.DataFrame:
    """One ext 1h file: t (bar open, ms UTC), open / high / low / close / volume; sorted, de-duplicated, partial bars dropped."""
    if name in C.EXCLUDED:
        raise ValueError(f"{name} is excluded")
    d = pl.read_parquet(C.EXT / f"{name}_1h.parquet")
    d = d.select(pl.col("ts").dt.epoch("ms").alias("t"), pl.col("open").cast(pl.Float64), pl.col("high").cast(pl.Float64),
                 pl.col("low").cast(pl.Float64), pl.col("close").cast(pl.Float64), pl.col("volume").cast(pl.Float64))
    d = d.sort("t").unique("t", keep="last").sort("t")
    return d.filter(pl.col("t") + C.H1 <= C.fetched_ms(name))


def et_cols(t: np.ndarray) -> dict[str, np.ndarray]:
    hr, mi, wd, ds = C.ny_parts(t)
    return {"et_hour": hr.astype(np.int16), "et_min": mi.astype(np.int16), "wd": wd.astype(np.int8), "ds": ds.astype(str)}


# ============================================================================================================== futures
def futures_flags(d: pl.DataFrame) -> dict[str, np.ndarray]:
    """D-EXT1H-QA flags per raw futures bar (unit-tested)."""
    t = d["t"].to_numpy().astype(np.int64)
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    e = et_cols(t)
    td = C.trade_date(t).astype(str)
    gap_prev = np.r_[np.inf, np.diff(t)]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.r_[np.nan, np.log(o[1:] / c[:-1])]
    defect = (gap_prev == C.H1) & (np.abs(g) > DEFECT_GAP)
    h17 = e["et_hour"] == 17
    offgrid = e["et_min"] != 0
    defect_dates = set(td[defect])
    expw = C.expiry_weeks()
    excl_date = np.array([(x in expw) or (x in defect_dates) or (x in C.EARLY) for x in td])
    remove = h17 | offgrid | excl_date
    return {"td": td, "defect": defect, "h17": h17, "offgrid": offgrid, "excl_date": excl_date, "remove": remove,
            "expiry": np.array([x in expw for x in td]), "early": np.array([x in C.EARLY for x in td]),
            "defect_date": np.array([x in defect_dates for x in td]), "gap_prev_ms": gap_prev, "open_gap": g, **e}


def adjust(t: np.ndarray, o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, keep: np.ndarray) -> dict[str, np.ndarray]:
    """Back-adjust the kept bars across removed blocks: ret_k = ln(C_k / C_{k-1}) between adjacent raw rows that are both kept,
    else ln(C_k / O_k); adjusted close = exp(cumsum(ret)) x C of the first kept bar; O / H / L scaled by the same factor.
    Returns the kept rows' t, adjusted OHLC and after_gap (first kept bar after a removed block, or the first bar)."""
    idx = np.where(keep)[0]
    if not len(idx):
        return {"t": np.array([], np.int64), "open": np.array([]), "high": np.array([]), "low": np.array([]), "close": np.array([]),
                "after_gap": np.array([], bool)}
    adjacent = np.r_[False, np.diff(idx) == 1]
    lc = np.log(c[idx])
    ret = np.where(adjacent, np.r_[0.0, np.diff(lc)], np.log(c[idx] / o[idx]))
    ret[0] = 0.0
    la = lc[0] + np.cumsum(ret)
    f = np.exp(la - lc)
    return {"t": t[idx], "open": o[idx] * f, "high": h[idx] * f, "low": lo[idx] * f, "close": np.exp(la), "after_gap": ~adjacent,
            "raw_open": o[idx], "raw_close": c[idx], "raw_high": h[idx], "raw_low": lo[idx]}


def house(t: np.ndarray, o, h, lo, c) -> tuple[np.ndarray, np.ndarray]:
    """tfrisk.dchecks.house_sigma_series on a bar series (t sorted): returns (t of surviving rows, sigma known at each row's
    open = sig_next of the previous surviving row)."""
    from ai_trader.research.tfrisk.dchecks import burn_days_for, house_sigma_series

    b = pl.DataFrame({"event_ts": pl.Series(np.asarray(t, np.int64)).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                      "open": np.asarray(o, float), "high": np.asarray(h, float), "low": np.asarray(lo, float), "close": np.asarray(c, float)})
    if b.height == 0:
        return np.array([], np.int64), np.array([])
    hs = house_sigma_series(b, burn_days_for(b["event_ts"].min().year))
    if hs.height < 2:
        return np.array([], np.int64), np.array([])
    tt = hs["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    sig = np.r_[np.nan, hs["sig_next"].to_numpy().astype(float)[:-1]]
    return tt, sig


def futures_panel(name: str, adjusted: bool = True) -> pl.DataFrame:
    """Per kept futures 1h bar: t, hour index, raw open / high / low / close, r = ln(C / O), sig, ses (midpoint session),
    et_hour, wd, ds (ET date of bar open), td (trade date), seg, after_gap, scored. adjusted=False: the arm on the raw
    continuous series (same removals, no back-adjustment: the splice / defect gaps enter the sigma)."""
    d = raw(name)
    f = futures_flags(d)
    t = d["t"].to_numpy().astype(np.int64)
    o, h, lo, c = (d[k].to_numpy().astype(float) for k in ("open", "high", "low", "close"))
    keep = ~f["remove"]
    a = adjust(t, o, h, lo, c, keep)
    if adjusted:
        tt, sig = house(a["t"], a["open"], a["high"], a["low"], a["close"])
    else:
        tt, sig = house(a["t"], a["raw_open"], a["raw_high"], a["raw_low"], a["raw_close"])
    sm = dict(zip(tt.tolist(), sig.tolist(), strict=True))
    s = np.array([sm.get(int(x), np.nan) for x in a["t"]], float)
    r = np.log(a["raw_close"] / a["raw_open"])
    e = et_cols(a["t"])
    td = C.trade_date(a["t"]).astype(str)
    ses = C.bar_session(a["t"]).astype(str)
    scored = np.isfinite(r) & np.isfinite(s) & (s > 0) & ~a["after_gap"]
    return pl.DataFrame({"sym": [name] * len(a["t"]), "t": a["t"], "hour": a["t"] // C.H1, "open": a["raw_open"], "high": a["raw_high"],
                         "low": a["raw_low"], "close": a["raw_close"], "r": r, "sig": s, "ses": ses, "et_hour": e["et_hour"], "wd": e["wd"],
                         "ds": e["ds"], "td": td, "seg": C.seg_of(a["t"]).astype(str), "after_gap": a["after_gap"], "scored": scored})


def agg4h(t: np.ndarray, o, h, lo, c) -> dict[str, np.ndarray]:
    """Complete 1h quartets on the UTC 4h grid -> 4h OHLC (sessig.data.agg_4h's rule)."""
    g = (np.asarray(t, np.int64) // (4 * C.H1)) * (4 * C.H1)
    df = pl.DataFrame({"t": np.asarray(t, np.int64), "g": g, "o": o, "h": h, "l": lo, "c": c}).sort("t")
    a = df.group_by("g").agg(pl.len().alias("n"), pl.col("t").min().alias("t0"), pl.col("t").max().alias("t1"), pl.col("o").first(),
                             pl.col("h").max(), pl.col("l").min(), pl.col("c").last())
    a = a.filter((pl.col("n") == 4) & (pl.col("t0") == pl.col("g")) & (pl.col("t1") == pl.col("g") + 3 * C.H1)).sort("g")
    return {"t": a["g"].to_numpy().astype(np.int64), "open": a["o"].to_numpy(), "high": a["h"].to_numpy(), "low": a["l"].to_numpy(),
            "close": a["c"].to_numpy()}


def cash_minutes(open_ms: np.ndarray, hours: int = 4) -> np.ndarray:
    """Minutes of [open, open + hours) in us_cash on a 5-minute grid (session_of at each 5-minute midpoint)."""
    open_ms = np.asarray(open_ms, np.int64)
    if not len(open_ms):
        return np.array([], np.int64)
    steps = hours * 12
    grid = (open_ms[:, None] + (np.arange(steps) * 5 + 2.5) * C.MIN).astype(np.int64)
    ses = C.session_of(grid.ravel()).reshape(grid.shape)
    return (ses == "us_cash").sum(axis=1) * 5


def agg4h_partial(t: np.ndarray, o, h, lo, c, bad: set) -> dict[str, np.ndarray]:
    """Exchange-style UTC 4h candles from the kept 1h bars: every bucket's bars (one or more; a gap inside a bucket can only be a
    market closure such as the 17:00 ET break, or a missing raw hour), provided the bucket holds no QA-removed bar (`bad` = buckets of removed bars other than the 17:00 ET break prints). The
    bucket holding the CME 17:00-18:00 break is a 3-hour candle and the Sunday-open bucket a short one, as a venue's 4h candles
    would be. (sessig's complete-quartet rule, built for 24 / 7 perps, drops those buckets and their returns leak into the next
    4h close-to-close, inflating the 4h sigma: the PS-1(d) null gave R4 0.87 under it; reported as an arm.)"""
    g = (np.asarray(t, np.int64) // (4 * C.H1)) * (4 * C.H1)
    df = pl.DataFrame({"t": np.asarray(t, np.int64), "g": g, "o": o, "h": h, "l": lo, "c": c}).sort("t")
    a = df.group_by("g").agg(pl.len().alias("n"), pl.col("t").min().alias("t0"), pl.col("t").max().alias("t1"), pl.col("o").first(),
                             pl.col("h").max(), pl.col("l").min(), pl.col("c").last())
    a = a.filter(~pl.col("g").is_in(sorted(bad))).sort("g")
    return {"t": a["g"].to_numpy().astype(np.int64), "open": a["o"].to_numpy(), "high": a["h"].to_numpy(), "low": a["l"].to_numpy(),
            "close": a["c"].to_numpy(), "n_hours": a["n"].to_numpy()}


def bad_buckets(name: str) -> set:
    d = raw(name)
    f = futures_flags(d)
    t = d["t"].to_numpy().astype(np.int64)
    rem = f["remove"] & ~f["h17"]
    return set(((t[rem] // (4 * C.H1)) * (4 * C.H1)).tolist())


def link4h(a: dict, q: dict) -> dict[str, np.ndarray]:
    """Complete quartets q (agg4h) of the kept adjusted 1h series a, re-linked for the sigma input: the return of quartet j is
    ln(C_j / P_j) with P_j = the close of the kept 1h bar just before the quartet's first bar (its own open if that bar is the
    first after a removed block), so each 4h sigma input spans its own 4 hours plus any market closure before it, as a 24 / 7
    venue's 4h series does; hours of dropped incomplete quartets (around the 17:00 ET break, the Sunday open, the Friday close)
    never leak into the next input. Returns the quartets with OHLC rescaled per quartet (ratios within a quartet unchanged)."""
    pos = {int(x): i for i, x in enumerate(a["t"])}
    first = np.array([pos[int(x)] for x in q["t"]], np.int64)
    prev = np.where(a["after_gap"][first] | (first == 0), a["open"][first], a["close"][np.maximum(first - 1, 0)])
    ret = np.log(q["close"] / prev)
    lc = np.log(q["close"][0]) + np.r_[0.0, np.cumsum(ret[1:])]
    f = np.exp(lc) / q["close"]
    return {"t": q["t"], "open": q["open"] * f, "high": q["high"] * f, "low": q["low"] * f, "close": np.exp(lc)}


def futures_4h(name: str, variant: str = "linked") -> pl.DataFrame:
    """4h panel. variant 'linked' (primary): complete quartets with link4h's sigma input; 'quartets': sessig's complete-quartet
    series as is (arm; PS-1(d) null 0.87 on ES); 'partial': agg4h_partial exchange-style candles (arm; null 1.07)."""
    d = raw(name)
    f = futures_flags(d)
    t = d["t"].to_numpy().astype(np.int64)
    o, h, lo, c = (d[k].to_numpy().astype(float) for k in ("open", "high", "low", "close"))
    a = adjust(t, o, h, lo, c, ~f["remove"])
    if variant == "partial":
        rem = f["remove"] & ~f["h17"]
        q = agg4h_partial(a["t"], a["open"], a["high"], a["low"], a["close"], set(((t[rem] // (4 * C.H1)) * (4 * C.H1)).tolist()))
    else:
        q = agg4h(a["t"], a["open"], a["high"], a["low"], a["close"])
        if variant == "linked":
            q = link4h(a, q)
    tt, sig = house(q["t"], q["open"], q["high"], q["low"], q["close"])
    sm = dict(zip(tt.tolist(), sig.tolist(), strict=True))
    s = np.array([sm.get(int(x), np.nan) for x in q["t"]], float)
    r = np.log(q["close"] / q["open"])
    td = C.trade_date(q["t"]).astype(str)
    return pl.DataFrame({"sym": [name] * len(q["t"]), "t": q["t"], "r": r, "sig": s, "cash_min": cash_minutes(q["t"]), "td": td,
                         "seg": C.seg_of(q["t"]).astype(str), "scored": np.isfinite(r) & np.isfinite(s) & (s > 0)})


# ================================================================================================================= ETFs
def etf_panel(name: str) -> pl.DataFrame:
    """Per ETF 1h bar: t, open / high / low / close, ET hour / minute, ds, r_cc (close to close, first bar of a day includes the
    overnight gap), r_in = ln(C / O), sig (house sigma known at the bar open), slot (0..6 = 09:30 .. 15:30 ET), seg."""
    d = raw(name)
    t = d["t"].to_numpy().astype(np.int64)
    o, h, lo, c = (d[k].to_numpy().astype(float) for k in ("open", "high", "low", "close"))
    e = et_cols(t)
    tt, sig = house(t, o, h, lo, c)
    sm = dict(zip(tt.tolist(), sig.tolist(), strict=True))
    s = np.array([sm.get(int(x), np.nan) for x in t], float)
    r_cc = np.r_[np.nan, np.diff(np.log(c))]
    slot = np.where(e["et_min"] == 30, e["et_hour"] - 9, -1).astype(np.int16)
    return pl.DataFrame({"sym": [name] * len(t), "t": t, "open": o, "high": h, "low": lo, "close": c, "et_hour": e["et_hour"],
                         "et_min": e["et_min"], "wd": e["wd"], "ds": e["ds"], "slot": slot, "r_cc": r_cc, "r_in": np.log(c / o), "sig": s,
                         "seg": C.seg_of(t).astype(str)})


def nyse_days_between(lo: str, hi: str) -> list[str]:
    from datetime import date, timedelta

    d, e = date.fromisoformat(lo), date.fromisoformat(hi)
    out = []
    while d <= e:
        s = d.isoformat()
        if C.nyse_day(s):
            out.append(s)
        d += timedelta(days=1)
    return out


def etf_days(p: pl.DataFrame) -> pl.DataFrame:
    """Per NYSE trading day of one ETF: complete (all 7 bars, full day), prev_ok (the previous NYSE trading day has its last
    bar: 15:30 on full days, 12:30 on early closes), r_open = ln(C_0930 / C_prev_last), gap = ln(O_0930 / C_prev_last),
    intra = ln(C_0930 / O_0930), r_h for h in 10..15 (close to close within the day; r_15 is the 30-minute 15:30 bar), mon,
    post_holiday (the previous weekday was an NYSE closure), seg (by the 09:30 bar open)."""
    days = nyse_days_between(p["ds"].min(), p["ds"].max())
    by = {}
    for row in p.iter_rows(named=True):
        if row["slot"] >= 0:
            by.setdefault(row["ds"], {})[int(row["slot"])] = row
    rows = []
    from datetime import date, timedelta

    for i, ds in enumerate(days):
        b = by.get(ds, {})
        early = ds in C.EARLY
        n_exp = 4 if early else 7
        complete = (not early) and all(k in b for k in range(7))
        prev = days[i - 1] if i > 0 else None
        pb = by.get(prev, {}) if prev else {}
        last_slot = (3 if prev in C.EARLY else 6) if prev else None
        prev_ok = bool(prev is not None and last_slot in pb)
        o0 = b.get(0)
        rec = {"ds": ds, "n_bars": len(b), "n_expected": n_exp, "complete": complete, "early": early, "prev_ok": prev_ok,
               "t_open": int(o0["t"]) if o0 else None, "mon": date.fromisoformat(ds).isoweekday() == 1}
        dprev = date.fromisoformat(ds) - timedelta(days=1)
        while dprev.isoweekday() > 5:
            dprev -= timedelta(days=1)
        rec["post_holiday"] = dprev.isoformat() in C.HOLIDAYS
        if o0 and prev_ok:
            cprev = pb[last_slot]["close"]
            rec["r_open"] = math.log(o0["close"] / cprev)
            rec["gap"] = math.log(o0["open"] / cprev)
            rec["intra"] = math.log(o0["close"] / o0["open"])
        else:
            rec["r_open"] = rec["gap"] = rec["intra"] = None
        for k in range(1, 7):
            hk = 9 + k
            rec[f"r_{hk}"] = math.log(b[k]["close"] / b[k - 1]["close"]) if (k in b and k - 1 in b) else None
        rows.append(rec)
    df = pl.DataFrame(rows, infer_schema_length=None)
    t0 = df["t_open"].to_numpy()
    seg = np.where(np.isfinite(t0.astype(float)), np.where(t0.astype(float) < C.CUT, "IS", "HO"), None)
    return df.with_columns(pl.Series("seg", seg.astype(object), dtype=pl.Utf8))


def etf_slots(p: pl.DataFrame) -> pl.DataFrame:
    """The ETF trading-slot grid for first passage: 7 slots per NYSE trading day (09:30 .. 15:30 ET); early-close days and
    days with missing bars leave NaN slots, so no window crosses them. Columns: k (global slot index), ds, slot, t, open, high,
    low, close, sig, seg (NaN-filled where the bar is missing)."""
    days = nyse_days_between(p["ds"].min(), p["ds"].max())
    grid = pl.DataFrame({"ds": np.repeat(days, 7), "slot": np.tile(np.arange(7, dtype=np.int16), len(days))}).with_row_index("k")
    q = p.filter(pl.col("slot") >= 0).select("ds", "slot", "t", "open", "high", "low", "close", "sig", "seg")
    q = q.filter(~pl.col("ds").is_in(sorted(C.EARLY)))
    return grid.join(q, on=["ds", "slot"], how="left").sort("k")


# ============================================================================================ perps (OSA-TFSESS-XFER)
def perp_panel() -> pl.DataFrame:
    """TFTRAIT's screened TradFi perp panel (bars_screen.parquet; Bybit LAST 1h klines, stock / ETF perps, house sigma known at
    the bar open), clean holdout bar opens [2026-07-01, 2026-12-01), excluded symbols dropped (SPYUSDT, gold tokens, CORZ /
    MARA), session = session_of(bar midpoint) (TFRISK's convention, the one the futures factors are fitted in)."""
    d = pl.read_parquet(C.TFT_OUT / "bars_screen.parquet", columns=["sym", "ev", "r2", "s2"])
    d = d.filter((pl.col("ev") >= C.CUT) & (pl.col("ev") < C.ms(2026, 12, 1)) & ~pl.col("sym").is_in(sorted(C.EXCLUDED))
                 & pl.col("r2").is_finite() & pl.col("s2").is_finite() & (pl.col("s2") > 0))
    ev = d["ev"].to_numpy().astype(np.int64)
    hrs = np.unique(ev // C.H1)
    ses_map = dict(zip(hrs.tolist(), C.bar_session(hrs * C.H1).tolist(), strict=True))
    ses = np.array([ses_map[int(x)] for x in ev // C.H1], dtype=object)
    day = ev // C.DAY
    return d.with_columns(pl.Series("ses", ses.astype(str)), pl.Series("cl", d["sym"] + "_" + pl.Series(day.astype(str))))


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
