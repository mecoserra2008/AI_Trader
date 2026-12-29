"""H-TRT-WKND: is each coin's weekend volatility discount its own? A coin's trailing 26-weekend Saturday / Sunday RV ratio
(shrunk to the pooled factor with w = n / (n + 13), fixed a priori) against the live R-ML-1 factors (execution/gate.py:98,
Tue-Fri filling the week to 7: the implied ratio to the Tue-Fri mean is 0.6 / 1.0625 for Saturday, 0.85 / 1.0625 for
Sunday). Loss QLIKE; one-sided DM on origin means (NW lag 4, HLN), Holm over Saturday and Sunday.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C

WINDOW_W = 26
KAPPA = 13.0
MIN_N = 4
HORIZON_W = 4
WEEK = 7 * C.DAY
FIRST_IS_ORIGIN = C.utc(2021, 7, 5)
FIRST_HO_ORIGIN = C.utc(2026, 7, 6)
DATA_END = C.utc(2026, 12, 28)          # Sunday 2026-12-27 is the last complete weekend


def pooled_ratio() -> dict[str, float]:
    wf = C.weekday_factors()
    return {"Sat": wf["Sat"] / wf["Tue"], "Sun": wf["Sun"] / wf["Tue"]}


def qlike(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    x = np.asarray(y, float) / np.asarray(f, float)
    return x - np.log(x) - 1.0


def weekly_ratios(bars: pl.DataFrame) -> pl.DataFrame:
    """Per symbol and Monday-anchored week: Sat / Sun RV over the mean Tue-Fri RV of the same week (complete days only)."""
    b = bars.sort(["symbol", "event_ts"]).with_columns(
        (pl.col("close").log() - pl.col("close").log().shift(1).over("symbol")).alias("r"),
        (pl.col("event_ts") - pl.col("event_ts").shift(1).over("symbol")).dt.total_hours().alias("gap"))
    b = b.filter((pl.col("gap") == 1) & pl.col("r").is_finite())
    day = b.group_by(["symbol", pl.col("event_ts").dt.date().alias("d")]).agg((pl.col("r") ** 2).sum().alias("rv"), pl.len().alias("n"))
    day = day.filter(pl.col("n") == 24).with_columns(pl.col("d").dt.weekday().alias("wd"),
                                                     (pl.col("d") - pl.duration(days=pl.col("d").dt.weekday() - 1)).alias("monday"))
    tf = day.filter(pl.col("wd").is_between(2, 5)).group_by(["symbol", "monday"]).agg(pl.col("rv").mean().alias("tf"), pl.len().alias("ntf"))
    tf = tf.filter(pl.col("ntf") == 4)
    sat = day.filter(pl.col("wd") == 6).select("symbol", "monday", pl.col("rv").alias("sat"))
    sun = day.filter(pl.col("wd") == 7).select("symbol", "monday", pl.col("rv").alias("sun"))
    w = tf.join(sat, on=["symbol", "monday"], how="left").join(sun, on=["symbol", "monday"], how="left")
    return w.with_columns((pl.col("sat") / pl.col("tf")).alias("Sat"), (pl.col("sun") / pl.col("tf")).alias("Sun")).sort(["symbol", "monday"])


def _load() -> pl.DataFrame:
    types = C.lake_symbol_types()
    bars = C.lake_bars("last", None, C.utc(2020, 12, 1), end=DATA_END)
    keep = [s for s in bars["symbol"].unique().to_list() if not C.is_tradfi(s, types) and s not in C.GOLD_LINKED]
    return weekly_ratios(bars.filter(pl.col("symbol").is_in(keep)))


def scores(w: pl.DataFrame, day: str, counts_only: bool = False) -> dict:
    """Per origin: mean over coins of [QLIKE(pool) - QLIKE(own)] and of [QLIKE(trailing pooled) - QLIKE(own)]."""
    fpool = pooled_ratio()[day]
    mondays = sorted(set(w["monday"].to_list()))
    m_ms = {m: C.ms(C.datetime(m.year, m.month, m.day, tzinfo=C.UTC)) for m in mondays}
    by = {}
    for (s,), g in w.group_by(["symbol"]):
        v = g.filter(pl.col(day).is_finite() & (pl.col(day) > 0))
        by[s] = (np.array([m_ms[m] for m in v["monday"].to_list()], np.int64), v[day].to_numpy())
    # all-coin weekly means for the trailing pooled control
    allw = w.filter(pl.col(day).is_finite() & (pl.col(day) > 0)).group_by("monday").agg(pl.col(day).mean().alias("m"), pl.len().alias("n"))
    am = {m_ms[m]: (x, n) for m, x, n in zip(allw["monday"].to_list(), allw["m"].to_list(), allw["n"].to_list(), strict=True)}
    out = []
    lo, hi = C.ms(FIRST_IS_ORIGIN), C.ms(DATA_END)
    for o in range(lo, hi + 1, WEEK):
        if o + HORIZON_W * WEEK > hi:
            break
        seg = "IS" if o + HORIZON_W * WEEK <= C.CUT_MS else ("HO" if o >= C.ms(FIRST_HO_ORIGIN) else "")
        if not seg:
            continue
        info_lo = o - WINDOW_W * WEEK          # weeks with monday in [o - 26 w, o - 1 w] are known at o (weekend ended o)
        tw = [am[k][0] for k in range(info_lo, o, WEEK) if k in am]
        f_trail = float(np.mean(tw)) if len(tw) >= MIN_N else np.nan
        d_pool, d_trail, n_c = [], [], 0
        for _s, (mt, y) in by.items():
            hist = y[(mt >= info_lo) & (mt < o)]
            n = len(hist)
            if n < MIN_N:
                continue
            tgt = y[(mt >= o) & (mt < o + HORIZON_W * WEEK)]
            if not len(tgt):
                continue
            n_c += 1
            if counts_only:
                continue
            wn = n / (n + KAPPA)
            f_own = wn * float(np.mean(hist)) + (1 - wn) * fpool
            lo_own = qlike(tgt, f_own).mean()
            d_pool.append(qlike(tgt, fpool).mean() - lo_own)
            if np.isfinite(f_trail):
                d_trail.append(qlike(tgt, f_trail).mean() - lo_own)
        if n_c:
            out.append({"origin": o, "seg": seg, "coins": n_c, "d_pool": float(np.mean(d_pool)) if d_pool else np.nan,
                        "d_trail": float(np.mean(d_trail)) if d_trail else np.nan})
    return {"rows": out}


def counts() -> dict:
    w = _load()
    res = {"symbols": w["symbol"].n_unique(), "weeks": w.height}
    for day in ("Sat", "Sun"):
        v = w.filter(pl.col(day).is_finite() & (pl.col(day) > 0))
        res[f"valid_{day}"] = v.height
        res[f"zero_or_missing_{day}"] = w.height - v.height
    sc = scores(w, "Sat", counts_only=True)  # origin / coin counts only (no loss is computed)
    res["origins"] = {sg: sum(r["seg"] == sg for r in sc["rows"]) for sg in ("IS", "HO")}
    res["coins_per_origin_median"] = {sg: float(np.median([r["coins"] for r in sc["rows"] if r["seg"] == sg] or [0])) for sg in ("IS", "HO")}
    res["pooled_ratio"] = pooled_ratio()
    return res


def study() -> dict:
    w = _load()
    res = {"pooled_ratio": pooled_ratio(), "symbols": w["symbol"].n_unique()}
    for day in ("Sat", "Sun"):
        rows = scores(w, day)["rows"]
        res[day] = {}
        for sg in ("IS", "HO"):
            x = [r for r in rows if r["seg"] == sg]
            dp = np.array([r["d_pool"] for r in x])
            dt = np.array([r["d_trail"] for r in x])
            res[day][sg] = {"origins": len(x), "coins_median": float(np.median([r["coins"] for r in x])) if x else None,
                            "dm_vs_live": C.dm(dp, 4), "dm_vs_trailing_pooled": C.dm(dt[np.isfinite(dt)], 4)}
        own = w.filter(pl.col(day).is_finite() & (pl.col(day) > 0))
        res[day]["desc"] = {sg: {"mean_ratio": float(own.filter(cond)[day].mean()), "median_ratio": float(own.filter(cond)[day].median())}
                            for sg, cond in (("IS", pl.col("monday") < C.CUT.date()), ("HO", pl.col("monday") >= C.CUT.date()))}
    C.save("wknd.json", res)
    return res


if __name__ == "__main__":
    print(study() if "study" in sys.argv else counts())
    _ = math
