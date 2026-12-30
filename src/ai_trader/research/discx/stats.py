"""DISCX statistics (frozen at the premise commit; unit-tested).

REP-TFDISC-ES (per segment): pooled OLS (intercept included) of the ETF gap g on the futures' closed-session move f, IVV on
ES_F and QQQ on NQ_F rows together; slope b and R^2 = corr(g, f)^2. Day-block bootstrap: the circular stationary bootstrap of
trading days (mean block 5, B 2,000; both ETFs' rows of a day move together). REGISTERED RULE (calibrated design-null, the
PS-1(d) finding: the ideation's percentile rule passed 8-16 % at the R^2 boundary and up to 10.5 % at the slope boundaries
on the real designs): on the segment's own f and day structure the simulator sim_y_day (y = b f + c s (sqrt(rho) z_day +
sqrt(1 - rho) z_row), z Student-t(4), s the centred 11-row RMS of f, rho from the premise) gives q95(b | 0.85) <= b <=
q05(b | 1.15) and R^2 >= max(0.70, q95(R^2 | 0.70)) for a pass; R^2 < q05(R^2 | 0.70) or b < q05(b | 0.85) or b > q95(b |
1.15) for a fail (2,000 draws per threshold, seed fixed; slope draws at the observed R^2 clipped to [0.70, 0.98] and median-
bias corrected); inconclusive otherwise or below 60 days. Decisive p = max of the design-null p values. The ideation's day-
block bootstrap percentile rule (slope 5th / 95th percentiles inside [0.85, 1.15], R^2 5th percentile >= 0.70; fail: slope
interval outside or R^2 95th percentile < 0.70) is a companion. Companions: Newey-West slope SE on the date-sorted rows (lag 10 rows), the residual open jump
G_res = 6.5 sum (g - f)^2 / sum oc^2 (cash hours, TFLONG units; unit slope), G_fit with the fitted line, G_etf = 6.5 sum
g^2 / sum oc^2, their bootstrap 90 % intervals, a delta-method interval of ln G_res on day totals (Newey-West lag 5) and the
allowance sqrt(1 + G / (k^2 H)).

MEC-NQDISC-NVDA (per segment): G_res_idio = 6.5 sum g_res^2 / sum oc^2 over the stock's rows, g_res = g - b_hat f. Passes iff
G_res_idio >= 1.5 and the day-block bootstrap 5th percentile (lb90) > 1.0; fails iff the 95th percentile (ub90) < 1.0;
inconclusive otherwise or below 60 days. p = share of G* <= 1.0.

MEC-TFDISC-MON-ES (per segment): D = R^2(Monday rows) - R^2(Tuesday-Friday rows) of the same segment, pooled pairs, each with
its own OLS line. Week bootstrap (ISO weeks resampled with replacement, B 2,000; a week carries its Monday and its Tuesday-
Friday rows) gives the companion percentile rule (5th percentile of D* > -0.05 passes, 95th < -0.05 fails). REGISTERED RULE
(calibrated design-null; PS-1(d): the week bootstrap passed 13.5-15.5 % at the margin on the Y2 design): with population
R^2_TF = clip(observed R^2_TF, 0.5, 0.97) and R^2_Mon = R^2_TF - 0.05 on the real Monday / Tuesday-Friday designs (sim_y_day),
pass iff D > q95(D*), fail iff D < q05(D*); inconclusive otherwise or below 30 Mondays. p = share of D* >= D.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


# ============================================================================ OLS (TFALLOW's frozen functions)
def ols(x, y) -> dict:
    from ai_trader.research.tfallow import stats as TA

    return TA.ols(x, y)


def wols(x, y, W) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.research.tfallow import stats as TA

    return TA.wols(x, y, W)


def nw_se_slope(x, y, lag: int = 10) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = ols(x, y)
    e = y - o["a"] - o["b"] * x
    xc = x - x.mean()
    sxx = float(xc @ xc)
    return math.sqrt(len(x) * C.nw_lrv(xc * e, lag)) / sxx if sxx > 0 else float("nan")


def allowance(G) -> dict:
    if G is None or not np.isfinite(G):
        return {}
    return {f"k{k}_H{H}": math.sqrt(1 + G / (k * k * H)) for k in C.KS for H in C.HS}


def day_sums(v: np.ndarray, day_idx: np.ndarray, n_days: int) -> np.ndarray:
    return np.bincount(day_idx, weights=np.asarray(v, float), minlength=n_days)


# ============================================================================ REP-TFDISC-ES
def disc_rule(b5, b95, r2_lb, r2_ub) -> tuple[bool, bool]:
    ok = bool(b5 >= C.B_LO and b95 <= C.B_HI and r2_lb >= C.R2_BAR)
    fail = bool(b95 < C.B_LO or b5 > C.B_HI or r2_ub < C.R2_BAR)
    return ok, fail


def disc_quick(f, g, day_idx, W_days) -> tuple[float, float, bool, bool]:
    """(b, R^2, pass, fail) of the registered segment rule (null simulations)."""
    o = ols(f, g)
    bb, rr = wols(f, g, W_days[:, day_idx])
    b5, b95 = np.nanquantile(bb, [0.05, 0.95])
    r5, r95 = np.nanquantile(rr, [0.05, 0.95])
    ok, fail = disc_rule(b5, b95, r5, r95)
    return o["b"], o["r2"], ok, fail


def residual(g, f, oc, day_idx, n_days, W_days=None) -> dict:
    g, f, oc = (np.asarray(v, float) for v in (g, f, oc))
    o = ols(f, g)
    e1, ef = g - f, g - o["a"] - o["b"] * f
    s_oc = float((oc ** 2).sum())
    out = {"n_rows": len(g), "G_etf": C.CASH_HOURS * float((g ** 2).sum()) / s_oc, "G_res": C.CASH_HOURS * float((e1 ** 2).sum()) / s_oc,
           "G_fit": C.CASH_HOURS * float((ef ** 2).sum()) / s_oc, "res_share": float((e1 ** 2).sum() / (g ** 2).sum()),
           "fit_share": float((ef ** 2).sum() / (g ** 2).sum()), "median_abs_g_minus_f_bp": float(np.median(np.abs(e1)) * 1e4)}
    a_d, b_d = day_sums(e1 ** 2, day_idx, n_days), day_sums(oc ** 2, day_idx, n_days)
    z = a_d / a_d.mean() - b_d / b_d.mean()
    se = math.sqrt(C.nw_lrv(z) / n_days)
    out["G_res_delta90"] = [out["G_res"] * math.exp(-1.645 * se), out["G_res"] * math.exp(1.645 * se)]
    out["se_ln_G_res_delta"] = se
    if W_days is not None:
        so = W_days @ b_d
        ge = C.CASH_HOURS * (W_days @ day_sums(g ** 2, day_idx, n_days)) / so
        gr = C.CASH_HOURS * (W_days @ a_d) / so
        out |= {"G_etf_90": [C.q(ge, 0.05), C.q(ge, 0.95)], "G_res_90": [C.q(gr, 0.05), C.q(gr, 0.95)]}
    out["allowance_etf"] = allowance(out["G_etf"])
    out["allowance_res"] = allowance(out["G_res"])
    out["allowance_fit"] = allowance(out["G_fit"])
    return out


def disc_seg(f, g, oc, ds: list[str], rho: float, n_boot: int = C.N_BOOT, seed: int = C.SEED, min_days: int = C.MIN_DAYS, W_days=None,
             n_cal: int = C.N_CAL) -> dict:
    """The registered segment rule (calibrated design-null, disc_cal / disc_rule_cal) with the day-block bootstrap
    percentile rule (disc_rule) and the residual allowance as companions."""
    from . import data as DA

    f, g, oc = (np.asarray(v, float) for v in (f, g, oc))
    day_idx, days = DA.day_index(ds)
    nd = len(days)
    if nd < min_days:
        out = {"n_rows": len(f), "n_days": nd, "pass": False, "fail": False, "verdict": "inconclusive", "why": f"{nd} days < {min_days}"}
        if len(f) > 2:
            out |= {k: v for k, v in ols(f, g).items() if k != "n"}
        return out
    o = ols(f, g)
    cal = disc_cal(f, day_idx, o["r2"], rho, b_hat=o["b"], n_cal=n_cal)
    ok, fail = disc_rule_cal(o["b"], o["r2"], cal)
    W = C.day_counts(nd, n_boot, seed) if W_days is None else W_days
    bb, rr = wols(f, g, W[:, day_idx])
    b5, b95, r5, r95 = C.q(bb, 0.05), C.q(bb, 0.95), C.q(rr, 0.05), C.q(rr, 0.95)
    pok, pfail = disc_rule(b5, b95, r5, r95)
    pb = {"p_b_lo_boot": C.p_le(bb, C.B_LO), "p_b_hi_boot": C.p_ge(bb, C.B_HI), "p_r2_boot": C.p_le(rr, C.R2_BAR)}
    se = nw_se_slope(f, g)
    return {"n_rows": len(f), "n_days": nd, "first": days[0], "last": days[-1], "b": o["b"], "a": o["a"], "r2": o["r2"], "cal": cal,
            "p_decisive": cal["p_decisive"], "b5_boot": b5, "b95_boot": b95, "r2_lb95_boot": r5, "r2_ub95_boot": r95, **pb,
            "pct_rule": "supports" if pok else ("contradicts" if pfail else "inconclusive"), "se_b_nw": se,
            "b_nw90": [o["b"] - 1.645 * se, o["b"] + 1.645 * se], "residual": residual(g, f, oc, day_idx, nd, W), "pass": ok, "fail": fail,
            "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def two_year(v1: str, v2: str) -> str:
    if v1 == "supports" and v2 == "supports":
        return "supports"
    if "contradicts" in (v1, v2):
        return "contradicts"
    return "inconclusive"


# ============================================================================ MEC-NQDISC-NVDA
def gres_rule(G: float, lb: float, ub: float) -> tuple[bool, bool]:
    return bool(G >= C.G_H1 and lb > C.G_H0), bool(ub < C.G_H0)


def gres_seg(g_res, oc, ds: list[str], n_boot: int = C.N_BOOT, seed: int = C.SEED, min_days: int = C.MIN_DAYS, W_days=None) -> dict:
    from . import data as DA

    g_res, oc = np.asarray(g_res, float), np.asarray(oc, float)
    day_idx, days = DA.day_index(ds)
    nd = len(days)
    a_d, b_d = day_sums(g_res ** 2, day_idx, nd), day_sums(oc ** 2, day_idx, nd)
    G = C.CASH_HOURS * a_d.sum() / b_d.sum() if b_d.sum() > 0 else float("nan")
    if nd < min_days:
        return {"n_days": nd, "G": G, "pass": False, "fail": False, "verdict": "inconclusive", "why": f"{nd} days < {min_days}"}
    W = C.day_counts(nd, n_boot, seed) if W_days is None else W_days
    boot = C.CASH_HOURS * (W @ a_d) / (W @ b_d)
    lb, ub = C.q(boot, 0.05), C.q(boot, 0.95)
    ok, fail = gres_rule(G, lb, ub)
    z = a_d / a_d.mean() - b_d / b_d.mean()
    se = math.sqrt(C.nw_lrv(z) / nd)
    return {"n_days": nd, "first": days[0], "last": days[-1], "G": G, "lb90": lb, "ub90": ub, "p_le_1": C.p_le(boot, C.G_H0),
            "p_decisive": C.p_le(boot, C.G_H0), "se_ln_G_delta": se, "G_delta90": [G * math.exp(-1.645 * se), G * math.exp(1.645 * se)],
            "allowance": allowance(G), "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def gres_quick(a_d, b_d, W) -> tuple[float, bool, bool]:
    G = C.CASH_HOURS * a_d.sum() / b_d.sum()
    boot = C.CASH_HOURS * (W @ a_d) / (W @ b_d)
    lb, ub = np.quantile(boot, [0.05, 0.95])
    ok, fail = gres_rule(G, lb, ub)
    return G, ok, fail


# ============================================================================ MEC-TFDISC-MON-ES
def mon_rule(d5: float, d95: float) -> tuple[bool, bool]:
    return bool(d5 > C.MON_MARGIN), bool(d95 < C.MON_MARGIN)


def week_index(wm: list[str], wt: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    weeks = sorted(set(wm) | set(wt))
    pos = {w: i for i, w in enumerate(weeks)}
    return np.array([pos[w] for w in wm], np.int64), np.array([pos[w] for w in wt], np.int64), weeks


def mon_quick(fm, gm, im, ft, gt, it, W_weeks) -> tuple[float, bool, bool]:
    _, rm = wols(fm, gm, W_weeks[:, im])
    _, rt = wols(ft, gt, W_weeks[:, it])
    d = rm - rt
    d5, d95 = np.nanquantile(d, [0.05, 0.95])
    ok, fail = mon_rule(d5, d95)
    return float(ols(fm, gm)["r2"] - ols(ft, gt)["r2"]), ok, fail


def mon_seg(fm, gm, wm: list[str], dm: list[str], ft, gt, wt: list[str], dt: list[str], rho: float, n_boot: int = C.N_BOOT, seed: int = C.SEED,
            min_mondays: int = C.MIN_MONDAYS, W_weeks=None, n_cal: int = C.N_CAL) -> dict:
    """The registered segment rule (calibrated design-null, mon_cal / mon_rule_cal) with the week-bootstrap percentile rule
    (mon_rule) as a companion."""
    from . import data as DA

    fm, gm, ft, gt = (np.asarray(v, float) for v in (fm, gm, ft, gt))
    n_mon = len(set(dm))
    om, ot = ols(fm, gm), ols(ft, gt)
    D = om["r2"] - ot["r2"]
    out = {"n_mondays": n_mon, "n_rows_mon": len(fm), "n_rows_tf": len(ft), "r2_mon": om["r2"], "r2_tf": ot["r2"], "b_mon": om["b"], "b_tf": ot["b"], "D": D}
    if n_mon < min_mondays:
        return out | {"pass": False, "fail": False, "verdict": "inconclusive", "why": f"{n_mon} Mondays < {min_mondays}"}
    dmi, _ = DA.day_index(dm)
    dti, _ = DA.day_index(dt)
    cal = mon_cal(fm, dmi, ft, dti, ot["r2"], rho, d_hat=D, n_cal=n_cal)
    ok, fail = mon_rule_cal(D, cal)
    im, it, weeks = week_index(wm, wt)
    W = C.iid_counts(len(weeks), n_boot, seed) if W_weeks is None else W_weeks
    bm, rm = wols(fm, gm, W[:, im])
    bt, rt = wols(ft, gt, W[:, it])
    d = rm - rt
    d5, d95 = C.q(d, 0.05), C.q(d, 0.95)
    pok, pfail = mon_rule(d5, d95)
    return out | {"n_weeks": len(weeks), "cal": cal, "p_decisive": cal["p_decisive"], "D_lb90_boot": d5, "D_ub90_boot": d95,
                  "p_boot": C.p_le(d, C.MON_MARGIN), "pct_rule": "supports" if pok else ("contradicts" if pfail else "inconclusive"),
                  "r2_mon_90": [C.q(rm, 0.05), C.q(rm, 0.95)], "r2_tf_90": [C.q(rt, 0.05), C.q(rt, 0.95)], "b_mon_90": [C.q(bm, 0.05), C.q(bm, 0.95)],
                  "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


# ============================================================================ simulator (PS-1(d); also used by the tests)
def local_scale(x, k: int = 5) -> np.ndarray:
    from ai_trader.research.tfallow import stats as TA

    return TA.local_scale(x, k)


def sim_y(x, b: float, r2: float, n_sim: int, rng, sig=None) -> np.ndarray:
    """(n_sim x n) y = b x + c sig z on the real design x, z Student-t(4) (unit variance), sig the local scale of x, c set so
    the population R^2 var(b x) / (var(b x) + c^2 mean sig^2) equals r2 (TFALLOW's simulator)."""
    from ai_trader.research.tfallow import stats as TA

    return TA.sim_y(np.asarray(x, float), b, r2, n_sim, rng, sig)


def sim_y_day(x, day_idx, b: float, r2: float, n_sim: int, rng, rho: float, sig=None) -> np.ndarray:
    """TFALLOW's simulator with a day-level shared shock: the noise of the rows of one day (IVV and QQQ) is c sig (sqrt(rho)
    z_day + sqrt(1 - rho) z_row), z Student-t(4) unit variance; c as in sim_y (population R^2 = r2). rho is the premise's
    correlation of the ES and NQ 09:00-09:30 ET moves (futures only)."""
    x = np.asarray(x, float)
    day_idx = np.asarray(day_idx, np.int64)
    sig = local_scale(x) if sig is None else sig
    c = math.sqrt(np.var(b * x) * (1 - r2) / (r2 * float(np.mean(sig ** 2))))
    nd = int(day_idx.max()) + 1
    z = math.sqrt(rho) * C.t4(rng, (n_sim, nd))[:, day_idx] + math.sqrt(1 - rho) * C.t4(rng, (n_sim, len(x)))
    return b * x[None, :] + c * sig[None, :] * z


def ols_rows(x, Y) -> tuple[np.ndarray, np.ndarray]:
    from ai_trader.research.tfallow import stats as TA

    return TA.ols_rows(np.asarray(x, float), Y)


# ============================================================================ calibrated design-null rules (registered; PS-1(d) finding)
def disc_cal(f, day_idx, r2_hat: float, rho: float, b_hat: float | None = None, n_cal: int = C.N_CAL, seed: int = C.SEED + 900) -> dict:
    """Design-null thresholds of REP-TFDISC-ES on the segment's own f and day structure (sim_y_day, seed fixed):
    r2_pass = q95(R^2* | b 1, population R^2 0.70), r2_con = q05 of the same; slope thresholds at population R^2 rc =
    clip(r0 - (median R^2* | r0 - r0), 0.70, 0.98), r0 = clip(r2_hat, 0.70, 0.98) (one-step median-bias correction, as TFALLOW):
    b_lo = q95(b* | 0.85), b_hi = q05(b* | 1.15), b_con_lo = q05(b* | 0.85), b_con_hi = q95(b* | 1.15)."""
    rng = np.random.default_rng(seed)
    f = np.asarray(f, float)
    sig = local_scale(f)
    _, r7 = ols_rows(f, sim_y_day(f, day_idx, 1.0, C.R2_BAR, n_cal, rng, rho, sig))
    r0 = float(min(max(r2_hat if np.isfinite(r2_hat) else C.R2_BAR, C.R2_BAR), 0.98))
    _, rm = ols_rows(f, sim_y_day(f, day_idx, 1.0, r0, n_cal, rng, rho, sig))
    rc = float(min(max(r0 - (float(np.median(rm)) - r0), C.R2_BAR), 0.98))
    b8, _ = ols_rows(f, sim_y_day(f, day_idx, C.B_LO, rc, n_cal, rng, rho, sig))
    b12, _ = ols_rows(f, sim_y_day(f, day_idx, C.B_HI, rc, n_cal, rng, rho, sig))
    out = {"r2_pass": float(np.quantile(r7, 0.95)), "r2_con": float(np.quantile(r7, 0.05)), "r2_cal": rc, "rho": rho,
           "b_lo": float(np.quantile(b8, 0.95)), "b_hi": float(np.quantile(b12, 0.05)), "b_con_lo": float(np.quantile(b8, 0.05)),
           "b_con_hi": float(np.quantile(b12, 0.95))}
    if b_hat is not None and np.isfinite(r2_hat):
        out["p_r2"] = float((1 + np.sum(r7 >= r2_hat)) / (n_cal + 1))
        out["p_b_lo"] = float((1 + np.sum(b8 >= b_hat)) / (n_cal + 1))
        out["p_b_hi"] = float((1 + np.sum(b12 <= b_hat)) / (n_cal + 1))
        out["p_decisive"] = max(out["p_r2"], out["p_b_lo"], out["p_b_hi"])
    return out


def disc_rule_cal(b: float, r2: float, cal: dict) -> tuple[bool, bool]:
    ok = bool(cal["b_lo"] <= b <= cal["b_hi"] and r2 >= max(C.R2_BAR, cal["r2_pass"]))
    fail = bool(r2 < cal["r2_con"] or b < cal["b_con_lo"] or b > cal["b_con_hi"])
    return ok, fail


def disc_quick_cal(f, g, day_idx, rho: float, n_cal: int = C.N_CAL_SIM) -> tuple[float, float, bool, bool]:
    o = ols(f, g)
    ok, fail = disc_rule_cal(o["b"], o["r2"], disc_cal(f, day_idx, o["r2"], rho, n_cal=n_cal))
    return o["b"], o["r2"], ok, fail


def mon_cal(fm, dm_idx, ft, dt_idx, r2_tf_hat: float, rho: float, d_hat: float | None = None, n_cal: int = C.N_CAL,
            seed: int = C.SEED + 950) -> dict:
    """Design-null thresholds of MEC-TFDISC-MON-ES on the segment's Monday and Tuesday-Friday designs (sim_y_day, b 1):
    D* = R^2*_Mon - R^2*_TF with population R^2_TF = rc = clip(r2_tf_hat, 0.5, 0.97) and R^2_Mon = rc - 0.05 (the margin):
    d_pass = q95(D*), d_fail = q05(D*); p = share of D* >= d_hat (+1 corrected)."""
    rng = np.random.default_rng(seed)
    rc = float(min(max(r2_tf_hat if np.isfinite(r2_tf_hat) else 0.9, 0.5), 0.97))
    _, rm = ols_rows(fm, sim_y_day(fm, dm_idx, 1.0, rc + C.MON_MARGIN, n_cal, rng, rho))
    _, rt = ols_rows(ft, sim_y_day(ft, dt_idx, 1.0, rc, n_cal, rng, rho))
    d = rm - rt
    out = {"rc_tf": rc, "rc_mon": rc + C.MON_MARGIN, "d_pass": float(np.quantile(d, 0.95)), "d_fail": float(np.quantile(d, 0.05)), "rho": rho}
    if d_hat is not None:
        out["p_decisive"] = float((1 + np.sum(d >= d_hat)) / (n_cal + 1))
    return out


def mon_rule_cal(d_hat: float, cal: dict) -> tuple[bool, bool]:
    return bool(d_hat > cal["d_pass"]), bool(d_hat < cal["d_fail"])


def mon_quick_cal(fm, gm, dm_idx, ft, gt, dt_idx, rho: float, n_cal: int = C.N_CAL_SIM) -> tuple[float, bool, bool]:
    r2m, r2t = ols(fm, gm)["r2"], ols(ft, gt)["r2"]
    ok, fail = mon_rule_cal(r2m - r2t, mon_cal(fm, dm_idx, ft, dt_idx, r2t, rho, n_cal=n_cal))
    return r2m - r2t, ok, fail
