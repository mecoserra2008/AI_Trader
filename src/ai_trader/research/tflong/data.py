"""TFLONG daily ETF rows (frozen at the premise commit). Read-only: data/research/cotx/raw/<ETF>.parquet (yfinance
history(period='max', auto_adjust=True) through ai_trader.research.cotx_data: OHLC scaled by the dividend / split factor, so
close = ext adj_close; D-ETFOPEN-QA), data/raw/ext/<ETF>_1d.parquet (raw OHLC; arm) and the index dailies (arm).

Per row (one NYSE trading day of one ETF), with p = the file's previous row:
  g   = ln(open / close_p)   the close-to-open gap (16:00 ET close -> 09:30 ET open: the closed session only)
  oc  = ln(close / open)     the cash session (6.5 h; 3.5 h on 13:00 ET early closes)
  kind  'weekday'      p is the previous NYSE trading day and the previous calendar day (Tuesday .. Friday);
        'monday'       this row is a Monday, p the Friday three days earlier, both NYSE days (a plain weekend);
        'post_holiday' p is the previous NYSE trading day but at least one NYSE closure weekday lies between (long weekends,
                       mid-week closures, 9/11, Sandy);
        'hole'         p is not the previous NYSE trading day (a missing row); 'first' (no p). Holes and firsts are unused.
  flags bad (open not finite, <= 0 or outside [low, high] by more than 1e-6 relative), stale (|g| < 1e-10: open equals the
        previous close), oc0 (|oc| < 1e-10), early (13:00 ET close by rule), extra_row (a row on a non-NYSE day: dropped).
Used rows: kind in {weekday, monday, post_holiday}, not bad, not stale. Stale opens are counted and reported; an arm keeps them.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl

from . import common as C


def read_daily(sym: str, src: str = "cotx") -> pl.DataFrame:
    """ds (ISO date), open / high / low / close; sorted, de-duplicated (last), non-positive closes dropped."""
    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    if src == "cotx":
        d = pl.read_parquet(C.COTX / f"{sym}.parquet").select(pl.col("date").dt.strftime("%Y-%m-%d").alias("ds"), "open", "high", "low", "close")
    elif src == "ext_raw":
        d = pl.read_parquet(C.EXT / f"{sym}_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("ds"), "open", "high", "low", "close")
    elif src == "index":
        d = pl.read_parquet(C.EXT / C.INDEX_ARM[sym]).select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("ds"), "open", "high", "low", "close")
    else:
        raise ValueError(src)
    d = d.with_columns(*(pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close")))
    return d.filter(pl.col("close").is_finite() & (pl.col("close") > 0)).unique("ds", keep="last").sort("ds")


def classify(prev_ds: str | None, ds: str) -> str:
    """Row kind from the previous row's date (unit-tested)."""
    if prev_ds is None:
        return "first"
    d, p = date.fromisoformat(ds), date.fromisoformat(prev_ds)
    days = C.nyse_days(prev_ds, ds)            # NYSE days in [prev, ds)
    if not days or days[-1] != prev_ds or len(days) != 1:
        return "hole"
    step = (d - p).days
    if step == 1 and 1 <= d.isoweekday() <= 5 and d.isoweekday() != 1:
        return "weekday"
    if step == 3 and d.isoweekday() == 1 and p.isoweekday() == 5:
        return "monday"
    return "post_holiday"


def rows(sym: str, src: str = "cotx") -> pl.DataFrame:
    """Per-row g, oc, kind, flags, week (ISO), seg label (A / B / gap / HO / later / none)."""
    d = read_daily(sym, src)
    nyse = np.array([C.nyse_day(x) for x in d["ds"].to_list()])
    extra = d.filter(~pl.Series(nyse))
    d = d.filter(pl.Series(nyse))
    ds = d["ds"].to_list()
    o, h, lo, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    kinds = [classify(ds[i - 1] if i else None, ds[i]) for i in range(len(ds))]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.log(o / pc)
        oc = np.log(c / o)
    bad = ~np.isfinite(o) | (o <= 0) | (o > h * (1 + 1e-6)) | (o < lo * (1 - 1e-6))
    stale = np.abs(g) < 1e-10
    out = pl.DataFrame({"sym": [sym] * len(ds), "ds": ds, "open": o, "close": c, "g": g, "oc": oc, "kind": kinds, "bad": bad,
                        "stale": stale, "oc0": np.abs(oc) < 1e-10, "early": [x in C.EARLY for x in ds],
                        "week": [C.iso_week(x) for x in ds], "seg": [seg_of(x) for x in ds]})
    return out.with_columns(pl.lit(extra.height).alias("n_extra_rows"))


def seg_of(ds: str) -> str:
    for e, (lo, hi) in C.ERAS.items():
        if lo <= ds < hi:
            return e
    if C.GAP_ARM[0] <= ds < C.GAP_ARM[1]:
        return "gap"
    if C.HO[0] <= ds < C.HO[1]:
        return "HO"
    if C.L_LO <= ds < C.L_HI:
        return "later"
    return "none"


def used(r: pl.DataFrame, keep_stale: bool = False) -> pl.DataFrame:
    m = pl.col("kind").is_in(["weekday", "monday", "post_holiday"]) & ~pl.col("bad") & pl.col("g").is_finite() & pl.col("oc").is_finite()
    if not keep_stale:
        m = m & ~pl.col("stale")
    return r.filter(m)


def day_matrix(tables: dict[str, pl.DataFrame], lo: str, hi: str, kinds=None, exclude_early: bool = False) -> dict:
    """Day x ETF arrays on the union of used rows with ds in [lo, hi): A = g^2, B = oc^2, N = 1 where used, Hh = cash hours
    (6.5 / 3.5 early), kind / week per day. Zeros where an ETF-day is not used."""
    syms = list(tables)
    parts = {}
    for s in syms:
        x = tables[s].filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
        if kinds is not None:
            x = x.filter(pl.col("kind").is_in(list(kinds)))
        if exclude_early:
            x = x.filter(~pl.col("early"))
        parts[s] = x
    days = sorted(set().union(*[set(parts[s]["ds"].to_list()) for s in syms])) if syms else []
    pos = {d: i for i, d in enumerate(days)}
    n, S = len(days), len(syms)
    A, B, N, Hh = (np.zeros((n, S)) for _ in range(4))
    kind = np.empty(n, dtype=object)
    for j, s in enumerate(syms):
        x = parts[s]
        if not x.height:
            continue
        ii = np.array([pos[d] for d in x["ds"].to_list()], np.int64)
        A[ii, j] = x["g"].to_numpy() ** 2
        B[ii, j] = x["oc"].to_numpy() ** 2
        N[ii, j] = 1.0
        Hh[ii, j] = np.where(x["early"].to_numpy(), C.EARLY_HOURS, C.CASH_HOURS)
        kind[ii] = np.array(x["kind"].to_list(), dtype=object)
    week = np.array([C.iso_week(d) for d in days], np.int64)
    return {"days": np.array(days), "syms": syms, "A": A, "B": B, "N": N, "H": Hh, "kind": kind, "week": week}


def equity_tables(src: str = "cotx", keep_stale: bool = False, syms=C.EQUITY_ETFS) -> dict[str, pl.DataFrame]:
    return {s: used(rows(s, src), keep_stale) for s in syms}


def ex_div_steps(sym: str) -> pl.DataFrame:
    """D-ETFOPEN-QA: per day the factor f = cotx close / ext raw close (the yfinance adjustment factor) and its log step from
    the previous day; steps are the ex-dividend (or split) dates."""
    a = read_daily(sym, "cotx").select("ds", pl.col("open").alias("ao"), pl.col("close").alias("ac"))
    b = pl.read_parquet(C.EXT / f"{sym}_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("open").alias("ro"),
                                                            pl.col("close").alias("rc"), pl.col("adj_close").alias("adj"))
    j = a.join(b, on="ds", how="inner").sort("ds")
    f = (j["ac"] / j["rc"]).to_numpy()
    lf = np.log(f)
    step = np.r_[np.nan, np.diff(lf)]
    return j.with_columns(pl.Series("f", f), pl.Series("dlf", step), (pl.col("ao") / pl.col("ro")).alias("f_open"))


def cash_hour_sum(x: pl.DataFrame) -> float:
    return float(np.where(x["early"].to_numpy(), C.EARLY_HOURS, C.CASH_HOURS).sum())


def log_ratio(a: float, b: float) -> float:
    return math.log(a / b) if a > 0 and b > 0 else float("nan")
