"""Weekend ids: AUD-WKM (the printed weekend central sigma) and OLD-VOL1-NW (R-VOL-1 / H-W1 on the weekends since).

AUD-WKM. The packet prints 'central sigma/h {sigma_rb_next} (m {wk_m})' (agent/session.py:296); research.frame.add_robust_vol
sets sigma_rb_next = sqrt(v_next) x m when bar t+1 lies in the TradFi weekend (Fri 17:00 ET -> Sun 18:00 ET, calendar.add_calendar
on event_ts). Per (symbol, weekend): the printed number at the Friday close = sigma_rb_next of the last bar before the
weekend's first bar (its close_ts = the first weekend bar's event_ts); realised = mean of the weekend bars' squared 1h log
returns. y = realised / printed^2. Weekends need >= 47 consecutive weekend bars (no gap) and a finite printed sigma.
  Registered statistic: B = ln(mean y) over coin-weekends (MRA-SIG-2's B). Reported: median ln y (the ideation's), ln(sum
  realised / sum printed^2), and the same at the pre-weekend robust sigma without m (sigma_rbc_next).
  Inference: two-way bootstrap (weekends iid x symbols iid when >= 10 symbols), 2000 draws; p = (1 + #B_b <= 0.14) / 2001;
  analytic companion: modelrisk.sig.analytic_logmean with weekends as the time index (Newey-West lag 1) and symbol clusters.

OLD-VOL1-NW. studies.weekend_outcomes (H-W1's code: calendar.weekend_table rv_ratio = weekend RV / (sigma_next at the Friday
close x sqrt(bars))) on new weekends; verdicts.h_w1's statistic: per weekend the cross-symbol mean rv_ratio; median over
weekends < 0.9 and share of weekends below 1 > 0.6; sign test P(X >= k | 0.5).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.oldread import common as C

BAR_WKM = math.log(1.15)
MIN_WK_BARS = 47


def wkm_rows(f: pl.DataFrame, sym: str) -> pl.DataFrame:
    """One row per complete weekend: weekend_id, t0 (first weekend bar open, ms), n, realised, printed, printed_rbc, wk_m."""
    from ai_trader.research.calendar import add_calendar

    if f.height < 500:
        return pl.DataFrame()
    g = add_calendar(f.select("event_ts", "close_ts", "ret", "sigma_rb_next", "sigma_rbc_next", "wk_m")).with_row_index("i")
    wk = g.filter(pl.col("tradfi_weekend"))
    if wk.height == 0:
        return pl.DataFrame()
    a = wk.group_by("weekend_id").agg(pl.col("i").min().alias("i0"), pl.col("i").max().alias("i1"), pl.len().alias("n"),
                                       (pl.col("ret") ** 2).mean().alias("realised"), pl.col("event_ts").min().alias("t0"),
                                       pl.col("close_ts").max().alias("t1"))
    a = a.filter((pl.col("n") >= MIN_WK_BARS) & (pl.col("i1") - pl.col("i0") + 1 == pl.col("n"))
                 & ((pl.col("t1") - pl.col("t0")).dt.total_hours() == pl.col("n")) & (pl.col("i0") >= 1))
    pre = g.select((pl.col("i") + 1).alias("i0"), pl.col("close_ts").alias("pre_close"), pl.col("sigma_rb_next").alias("printed"),
                   pl.col("sigma_rbc_next").alias("printed_rbc"), "wk_m")
    j = a.join(pre, on="i0", how="inner").filter((pl.col("pre_close") == pl.col("t0")) & pl.col("printed").is_finite() & (pl.col("printed") > 0)
                                                 & pl.col("realised").is_finite())
    return j.select(pl.lit(sym).alias("symbol"), "weekend_id", pl.col("t0").dt.epoch("ms").alias("t0_ms"), "n", "realised", "printed", "printed_rbc", "wk_m",
                    (pl.col("realised") / pl.col("printed") ** 2).alias("y"), (pl.col("realised") / pl.col("printed_rbc") ** 2).alias("y_rbc"))


def wkm_stat(df: pl.DataFrame, col: str = "y", n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    from ai_trader.research.modelrisk import sig as MS

    d = df.filter(pl.col(col).is_finite() & (pl.col(col) > 0))
    if d.height < 20:
        return {"n": d.height, "empty": True}
    wks = sorted(d["weekend_id"].unique().to_list())
    syms = sorted(d["symbol"].unique().to_list())
    wi = {x: i for i, x in enumerate(wks)}
    si = {x: i for i, x in enumerate(syms)}
    S = np.zeros((len(wks), len(syms)))
    N = np.zeros_like(S)
    ii = np.array([wi[x] for x in d["weekend_id"].to_list()])
    jj = np.array([si[x] for x in d["symbol"].to_list()])
    np.add.at(S, (ii, jj), d[col].to_numpy())
    np.add.at(N, (ii, jj), 1.0)
    an = MS.analytic_logmean(S, N, lag=1)
    rng = np.random.default_rng(seed)
    nw_, ns = S.shape
    sb = ns >= 10
    draws = np.empty(n_boot)
    for b in range(n_boot):
        ww = np.bincount(rng.integers(0, nw_, nw_), minlength=nw_).astype(float)
        ws = np.bincount(rng.integers(0, ns, ns), minlength=ns).astype(float) if sb else np.ones(ns)
        num, den = ww @ S @ ws, ww @ N @ ws
        draws[b] = math.log(num / den) if num > 0 and den > 0 else np.nan
    lv = np.log(d[col].to_numpy())
    B = an["B"]
    p = C.p_ge_boot(draws, BAR_WKM)
    p_os = C.p_le_boot(draws, -BAR_WKM)
    z = (B - BAR_WKM) / an["se"] if an["se"] > 0 else float("nan")
    zo = (B + BAR_WKM) / an["se"] if an["se"] > 0 else float("nan")
    num_col = "realised"
    den = (d["printed"] ** 2) if col == "y" else (d["printed_rbc"] ** 2)
    return {"B": B, "mean_y": an["ybar"], "se_analytic": an["se"], "ci95": [float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))],
            "ci90": [float(np.nanquantile(draws, 0.05)), float(np.nanquantile(draws, 0.95))], "p": p, "p_analytic": C.norm_sf(z) if np.isfinite(z) else None,
            "p_overstates": p_os, "p_overstates_analytic": (1 - C.norm_sf(zo)) if np.isfinite(zo) else None,
            "median_ln": float(np.median(lv)), "ln_ratio_of_means": float(math.log(d[num_col].sum() / den.sum())),
            "share_y_gt_1": float((d[col] > 1).mean()), "n": d.height, "weekends": nw_, "symbols": ns, "sym_boot": sb,
            "median_wk_m": float(d["wk_m"].median())}


def wkm_rule(st: dict, alpha: float = 0.05) -> dict:
    if not st or st.get("empty"):
        return {"pass": False, "fail": False, "p": None, "p_analytic": None}
    return {"pass": bool(st["B"] >= BAR_WKM and st["p"] < alpha), "fail": bool(st["ci90"][1] < BAR_WKM), "p": st["p"], "p_analytic": st["p_analytic"],
            "overstates": bool(st["B"] <= -BAR_WKM and st["p_overstates"] < alpha)}


# ============================================================================ OLD-VOL1-NW
def vol1_rows(f: pl.DataFrame, sym: str) -> pl.DataFrame:
    from ai_trader.research.studies import weekend_outcomes

    if f.height < 24 * 30:
        return pl.DataFrame()
    w = weekend_outcomes(f)
    if w.height == 0:
        return w
    return w.select(pl.lit(sym).alias("symbol"), "weekend_id", "rv_ratio", "bars", pl.col("end_ts").alias("event_ts"))


def vol1_stat(w: pl.DataFrame, weekends: list[str]) -> dict:
    from ai_trader.research.verdicts import _by_weekend

    d = w.filter(pl.col("weekend_id").is_in(weekends))
    if d.height == 0:
        return {"n_weekends": 0, "empty": True}
    x = _by_weekend(d, "rv_ratio")
    per = d.group_by("weekend_id").agg(pl.col("rv_ratio").cast(pl.Float64).fill_nan(None).mean().alias("m"), pl.len().alias("n_sym")).sort("weekend_id")
    k = int((x < 1).sum())
    med, frac = float(np.median(x)), float((x < 1).mean())
    return {"median_rv_ratio": med, "frac_below_1": frac, "n_weekends": len(x), "k_below_1": k, "p_sign": C.binom_sf(k, len(x)),
            "p_sign_above": C.binom_sf(len(x) - k, len(x)), "per_weekend": per.to_dicts(), "coin_weekends": d.height,
            "symbols": int(d["symbol"].n_unique()), "coin_median": float(d["rv_ratio"].median())}


def vol1_rule(st: dict, alpha: float = 0.05) -> dict:
    if not st or st.get("empty"):
        return {"pass": False, "fail": False, "p": None}
    ok = st["median_rv_ratio"] < 0.9 and st["frac_below_1"] > 0.6
    return {"pass": bool(ok and st["p_sign"] < alpha), "fail": bool(st["median_rv_ratio"] > 1 and st["p_sign_above"] < alpha), "criterion": bool(ok),
            "p": st["p_sign"], "p_analytic": st["p_sign"]}
