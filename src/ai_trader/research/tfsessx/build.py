"""TFSESSX builders: panels -> the day-total arrays each registered statistic reads (shared by the premise's null simulations,
the power simulations and the run; frozen at the premise commit)."""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C
from . import stats as ST


# ============================================================================================ REP-TFSESS-ES and arms
def fut_totals(panels: list[pl.DataFrame], seg: str, sessions: tuple[str, ...], r_col: str = "r", sig_col: str = "sig",
               hours: tuple[int, ...] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Day totals (trade date) of r^2 and sigma^2 over the scored bars of `sessions` in segment `seg`, instruments pooled.
    hours: restrict to bars opening at these ET hours (arms). Returns (days, A, B, n_bars)."""
    parts = []
    for p in panels:
        q = p.filter(pl.col("scored") & (pl.col("seg") == seg) & pl.col("ses").is_in(list(sessions)))
        if hours is not None:
            q = q.filter(pl.col("et_hour").is_in(list(hours)))
        parts.append(q.select("td", pl.col(r_col).alias("r"), pl.col(sig_col).alias("s")))
    q = pl.concat(parts)
    if q.height == 0:
        return np.array([]), np.array([]), np.array([]), 0
    r, s = q["r"].to_numpy(), q["s"].to_numpy()
    days, A, B = ST.day_totals(q["td"].to_numpy(), r * r, s * s)
    return days, A, B, q.height


def fut4h_totals(panels: list[pl.DataFrame], seg: str, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """4h bars: kind 'cash2h' (cash_min >= 120), 'none' (cash_min == 0), 'partial', 'all'."""
    parts = []
    for p in panels:
        q = p.filter(pl.col("scored") & (pl.col("seg") == seg))
        if kind == "cash2h":
            q = q.filter(pl.col("cash_min") >= C.CASH4H_MIN)
        elif kind == "none":
            q = q.filter(pl.col("cash_min") == 0)
        elif kind == "partial":
            q = q.filter((pl.col("cash_min") > 0) & (pl.col("cash_min") < C.CASH4H_MIN))
        parts.append(q.select("td", "r", pl.col("sig").alias("s")))
    q = pl.concat(parts)
    if q.height == 0:
        return np.array([]), np.array([]), np.array([]), 0
    r, s = q["r"].to_numpy(), q["s"].to_numpy()
    days, A, B = ST.day_totals(q["td"].to_numpy(), r * r, s * s)
    return days, A, B, q.height


# ================================================================================================ REP-TFOPEN-ETF
def g_arrays(day_tables: dict[str, pl.DataFrame], seg: str, open_col: str = "r_open", hours=C.G_HOURS,
             days_filter: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A (n_days x S) = open_col^2 and B (n_days x S x H) = r_h^2 on the union of the symbols' used days (complete, prev_ok,
    segment); zeros where a symbol-day is not used. days_filter: 'mon' / 'post_holiday' / 'other' (arms)."""
    syms = list(day_tables)
    used = {}
    for s in syms:
        d = day_tables[s].filter(pl.col("complete") & pl.col("prev_ok") & (pl.col("seg") == seg) & pl.col(open_col).is_not_null())
        for h in hours:
            d = d.filter(pl.col(f"r_{h}").is_not_null())
        if days_filter == "mon":
            d = d.filter(pl.col("mon"))
        elif days_filter == "post_holiday":
            d = d.filter(pl.col("post_holiday"))
        elif days_filter == "other":
            d = d.filter(~pl.col("mon") & ~pl.col("post_holiday"))
        used[s] = d
    days = sorted(set().union(*[set(used[s]["ds"].to_list()) for s in syms]))
    pos = {d: i for i, d in enumerate(days)}
    A = np.zeros((len(days), len(syms)))
    B = np.zeros((len(days), len(syms), len(hours)))
    for j, s in enumerate(syms):
        d = used[s]
        ii = np.array([pos[x] for x in d["ds"].to_list()], np.int64)
        if not len(ii):
            continue
        A[ii, j] = d[open_col].to_numpy() ** 2
        for k, h in enumerate(hours):
            B[ii, j, k] = d[f"r_{h}"].to_numpy() ** 2
    return np.array(days), A, B


def fut_g_arrays(panels: dict[str, pl.DataFrame], seg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ES / NQ arm (no gap): A = r^2 of the bar opening 09:00 ET, B = r^2 of the bars opening 10:00 .. 15:00 ET, on full NYSE
    trade dates where all seven bars are scored."""
    syms = list(panels)
    per = {}
    for s in syms:
        q = panels[s].filter(pl.col("scored") & (pl.col("seg") == seg) & pl.col("et_hour").is_in([9, *C.FUT_CASH_HOURS]) & (pl.col("ses") == "us_cash"))
        w = q.pivot(on="et_hour", index="td", values="r", aggregate_function="first")
        cols = [str(h) for h in (9, *C.FUT_CASH_HOURS)]
        if not all(c in w.columns for c in cols):
            per[s] = pl.DataFrame()
            continue
        per[s] = w.drop_nulls(cols)
    days = sorted(set().union(*[set(per[s]["td"].to_list()) for s in syms if per[s].height]))
    pos = {d: i for i, d in enumerate(days)}
    H = len(C.FUT_CASH_HOURS)
    A = np.zeros((len(days), len(syms)))
    B = np.zeros((len(days), len(syms), H))
    for j, s in enumerate(syms):
        w = per[s]
        if not w.height:
            continue
        ii = np.array([pos[x] for x in w["td"].to_list()], np.int64)
        A[ii, j] = w["9"].to_numpy() ** 2
        for k, h in enumerate(C.FUT_CASH_HOURS):
            B[ii, j, k] = w[str(h)].to_numpy() ** 2
    return np.array(days), A, B


# =============================================================================================== MEC-TFOPEN-SPAN
def fut_span_rows(p: pl.DataFrame, k: float = C.SPAN_K, H: int = C.SPAN_H) -> pl.DataFrame:
    """Origins at every kept futures bar with a complete H-hour window (consecutive hours) and a finite sigma; spanning iff the
    origin opens 06:00, 07:00, 08:00 or 09:00 ET on an NYSE trading day (its [t, t + 4 h) window contains 09:30 ET)."""
    hours = p["hour"].to_numpy().astype(np.int64)
    o, hi, lo, sig = (p[c].to_numpy().astype(float) for c in ("open", "high", "low", "sig"))
    ok, y = ST.span_origins(hours, o, hi, lo, sig, k, H)
    ok &= ~p["after_gap"].to_numpy()
    nyse = np.array([C.nyse_day(x) for x in p["ds"].to_list()])
    span = np.isin(p["et_hour"].to_numpy(), [6, 7, 8, 9]) & nyse
    return pl.DataFrame({"td": p["td"], "seg": p["seg"], "y": y, "span": span, "ok": ok}).filter(pl.col("ok"))


def etf_span_rows(g: pl.DataFrame, k: float = C.SPAN_K, H: int = C.SPAN_H) -> pl.DataFrame:
    """Origins at every trading slot with H consecutive present slots (trading time); spanning iff the window crosses the
    overnight, i.e. the origin is the 13:30, 14:30 or 15:30 ET bar (its window holds the next day's 09:30 bar)."""
    kk = g["k"].to_numpy().astype(np.int64)
    o, hi, lo, sig = (g[c].fill_null(np.nan).to_numpy().astype(float) for c in ("open", "high", "low", "sig"))
    ok, y = ST.span_origins(kk, o, hi, lo, sig, k, H)
    span = np.isin(g["slot"].to_numpy(), [4, 5, 6])
    return pl.DataFrame({"td": g["ds"], "seg": g["seg"], "y": y, "span": span, "ok": ok}).filter(pl.col("ok") & pl.col("seg").is_not_null())


def span_totals(rows: list[pl.DataFrame], seg: str) -> dict:
    q = pl.concat(rows).filter(pl.col("seg") == seg)
    return ST.span_totals(q["td"].to_numpy(), q["y"].to_numpy().astype(float), q["span"].to_numpy().astype(bool))
