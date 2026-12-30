"""TFALLOW statistics (frozen at the premise commit; unit-tested).

MEC-TFPERP-DISC (per segment): OLS of the ETF gap g on the perp's closed-session move x (intercept included): slope b and
R^2 = corr(g, x)^2. Decision: the calibrated design-null rule (PS-1(d) finding: the percentile day bootstrap passed 7-11 %
at the slope boundary and 11-40 % at the R^2 boundary on the real designs). On the segment's own x, the PS-1(d) simulator
(y = b x + c s z, z Student-t(4), s the centred 11-row RMS of x) gives the thresholds (disc_cal; 2,000 draws each, seed fixed):
the segment passes iff q95(b | b = 0.8) <= b <= q05(b | b = 1.2) (TOST at 5 % each side, population R^2 at the observed R^2
clipped to [0.4, 0.98] and median-bias corrected) and R^2 >= max(0.6, q95(R^2 | population R^2 0.6)); it fails iff R^2 < q05(R^2 | 0.4) or b <
q05(b | 0.8) or b > q95(b | 1.2) (the ideation's 'ub90 < 0.4' / 'interval outside the band'); inconclusive otherwise or with
fewer than 25 rows. Companions: the stationary day bootstrap (mean block 5, B 2,000) percentile intervals of b and R^2, the
bootstrap TOST p and the Newey-West (lag 5) standard error of b.

Residual allowance (descriptive): G_etf = 6.5 sum g^2 / sum oc^2 (TFLONG's G on the same rows), G_res = 6.5 sum (g - x)^2 /
sum oc^2 (the perp's open jump left after its 09:00 ET price, unit slope), G_fit with the fitted line, the residual share
sum (g - x)^2 / sum g^2, and the allowance sqrt(1 + G / (k^2 H)).

OSA-GTRAIL-ETF (per era): per calendar quarter, G_next = 6.5 sum a / sum b over the quarter's used days, G_trail over the 252
used days before its first day and G_exp over every used day before it (a = sum g^2, b = sum oc^2 over the four ETFs of a
day). e_trail = ln(G_next / G_trail), e_exp = ln(G_next / G_exp). The mean of e_trail minus the design bias (the mean of e_trail
under the premise's constant-G null on the era's real design) with a Newey-West (lag 4) standard error and a Student-t
90 % interval (n - 1 df). DM: d = e_trail^2 - e_exp^2, one-sided t test of mean d < 0 (NW lag 4). Era passes iff the interval
lies inside [ln 0.8, ln 1.25], MSLE_trail < MSLE_exp and p_DM < 0.10; fails iff the interval lies wholly outside the band;
inconclusive otherwise or with fewer than 20 quarters.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


# ============================================================================ MEC-TFPERP-DISC
def ols(x: np.ndarray, y: np.ndarray) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    sxx, syy, sxy = float(((x - mx) ** 2).sum()), float(((y - my) ** 2).sum()), float(((x - mx) * (y - my)).sum())
    b = sxy / sxx if sxx > 0 else float("nan")
    a = my - b * mx
    r2 = sxy * sxy / (sxx * syy) if sxx > 0 and syy > 0 else float("nan")
    return {"b": b, "a": a, "r2": r2, "n": len(x)}


def wols(x: np.ndarray, y: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted OLS slope and R^2 for each row of W (B x n multiplicities)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sw = W.sum(axis=1)
    mx, my = W @ x / sw, W @ y / sw
    sxx = W @ (x * x) / sw - mx * mx
    syy = W @ (y * y) / sw - my * my
    sxy = W @ (x * y) / sw - mx * my
    with np.errstate(divide="ignore", invalid="ignore"):
        return sxy / sxx, sxy * sxy / (sxx * syy)


def nw_se_slope(x: np.ndarray, y: np.ndarray, lag: int = C.NW_LAG) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = ols(x, y)
    e = y - o["a"] - o["b"] * x
    xc = x - x.mean()
    n = len(x)
    sxx = float(xc @ xc)
    return math.sqrt(n * C.nw_lrv(xc * e, lag)) / sxx if sxx > 0 else float("nan")


def local_scale(x: np.ndarray, k: int = C.SCALE_K) -> np.ndarray:
    """Centred rolling RMS of x over +-k rows (the design's local volatility for the PS-1(d) simulator)."""
    x = np.asarray(x, float)
    n = len(x)
    c2 = np.r_[0.0, np.cumsum(x * x)]
    lo, hi = np.maximum(np.arange(n) - k, 0), np.minimum(np.arange(n) + k + 1, n)
    return np.sqrt((c2[hi] - c2[lo]) / (hi - lo))


def sim_y(x: np.ndarray, b: float, r2: float, n_sim: int, rng: np.random.Generator, sig: np.ndarray | None = None) -> np.ndarray:
    """(n_sim x n) gaps y = b x + c sig z on the real design x: z Student-t(4) (unit variance), sig = local_scale(x), c set so
    that the population R^2 var(b x) / (var(b x) + c^2 mean sig^2) equals r2. The PS-1(d) simulator and the calibration DGP."""
    x = np.asarray(x, float)
    sig = local_scale(x) if sig is None else sig
    c = math.sqrt(np.var(b * x) * (1 - r2) / (r2 * float(np.mean(sig ** 2))))
    return b * x[None, :] + c * sig[None, :] * C.t4(rng, (n_sim, len(x)))


def ols_rows(x: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS slope and R^2 of each row of Y on x."""
    xc = np.asarray(x, float) - np.mean(x)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    sxy = Yc @ xc
    sxx = float(xc @ xc)
    with np.errstate(divide="ignore", invalid="ignore"):
        return sxy / sxx, sxy * sxy / (sxx * (Yc * Yc).sum(axis=1))


def disc_cal(x: np.ndarray, r2_hat: float, n_cal: int = C.N_CAL, seed: int = C.SEED + 900, b_hat: float | None = None) -> dict:
    """Design-null thresholds of the registered rule on the design x (calibrated design-null rule; seed fixed):
    r2_pass = q95 of R^2 at population R^2 0.6, r2_con = q05 at 0.4 (b = 1); slope thresholds at b = 0.8 and 1.2 with the
    population R^2 rc = clip(r0 - (median R^2 | r0) + r0, 0.4, 0.98), r0 = clip(r2_hat, 0.4, 0.98) (a one-step median-bias
    correction: the sample R^2 overstates the population R^2 under t(4) noise; PS-1(d) finding on the 28-row IS design):
    b_lo = q95(b | 0.8), b_hi = q05(b | 1.2), b_con_lo = q05(b | 0.8), b_con_hi = q95(b | 1.2)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    sig = local_scale(x)
    _, r6 = ols_rows(x, sim_y(x, 1.0, C.R2_BAR, n_cal, rng, sig))
    _, r4 = ols_rows(x, sim_y(x, 1.0, C.R2_CONTRA, n_cal, rng, sig))
    rc0 = float(min(max(r2_hat if np.isfinite(r2_hat) else C.R2_CONTRA, C.R2_CONTRA), 0.98))
    _, rm = ols_rows(x, sim_y(x, 1.0, rc0, n_cal, rng, sig))       # one-step median-bias correction of the plug-in R^2
    rc = float(min(max(rc0 - (float(np.median(rm)) - rc0), C.R2_CONTRA), 0.98))
    b8, _ = ols_rows(x, sim_y(x, C.B_LO, rc, n_cal, rng, sig))
    b12, _ = ols_rows(x, sim_y(x, C.B_HI, rc, n_cal, rng, sig))
    out = {"r2_pass": float(np.quantile(r6, 0.95)), "r2_con": float(np.quantile(r4, 0.05)), "r2_cal": rc,
           "b_lo": float(np.quantile(b8, 0.95)), "b_hi": float(np.quantile(b12, 0.05)),
           "b_con_lo": float(np.quantile(b8, 0.05)), "b_con_hi": float(np.quantile(b12, 0.95))}
    if b_hat is not None and np.isfinite(r2_hat):
        # design-null p values (companions; decisive p = the largest): R^2 against population 0.6, b against 0.8 and 1.2
        out["p_r2"] = float((1 + np.sum(r6 >= r2_hat)) / (n_cal + 1))
        out["p_b_lo"] = float((1 + np.sum(b8 >= b_hat)) / (n_cal + 1))
        out["p_b_hi"] = float((1 + np.sum(b12 <= b_hat)) / (n_cal + 1))
        out["p_decisive"] = max(out["p_r2"], out["p_b_lo"], out["p_b_hi"])
    return out


def disc_rule(b: float, r2: float, cal: dict) -> tuple[bool, bool]:
    """(pass, fail) of the registered segment rule given the design-null thresholds."""
    ok = bool(cal["b_lo"] <= b <= cal["b_hi"] and r2 >= max(C.R2_BAR, cal["r2_pass"]))
    fail = bool(r2 < cal["r2_con"] or b < cal["b_con_lo"] or b > cal["b_con_hi"])
    return ok, fail


def disc_test(x: np.ndarray, y: np.ndarray, W: np.ndarray | None = None, n_boot: int = C.N_BOOT, seed: int = C.SEED,
              min_days: int = C.MIN_DAYS) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < min_days:
        return {"n": int(n), "b": None, "r2": None, "pass": False, "fail": False, "verdict": "inconclusive", "why": f"{n} rows < {min_days}"}
    o = ols(x, y)
    cal = disc_cal(x, o["r2"], b_hat=o["b"])
    ok, fail = disc_rule(o["b"], o["r2"], cal)
    if W is None:
        W = C.stationary_counts(n, n_boot, seed)
    bb, rr = wols(x, y, W)
    fb = bb[np.isfinite(bb)]
    p_lo = float((np.sum(fb - o["b"] + C.B_LO >= o["b"]) + 1) / (len(fb) + 1))     # H0 b <= 0.8 (companion)
    p_hi = float((np.sum(fb - o["b"] + C.B_HI <= o["b"]) + 1) / (len(fb) + 1))     # H0 b >= 1.2 (companion)
    se = nw_se_slope(x, y)
    return {"n": int(n), "b": o["b"], "a": o["a"], "r2": o["r2"], "cal": cal, "b5_boot": C.q(bb, 0.05), "b95_boot": C.q(bb, 0.95),
            "r2_lb90_boot": C.q(rr, 0.05), "r2_ub90_boot": C.q(rr, 0.95), "p_tost_boot": max(p_lo, p_hi), "se_b_nw": se,
            "b_nw90": [o["b"] - 1.645 * se, o["b"] + 1.645 * se] if np.isfinite(se) else None,
            "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def disc_quick(x: np.ndarray, y: np.ndarray, n_cal: int = C.N_CAL) -> tuple[float, float, bool, bool]:
    """(b, R^2, pass, fail) with the registered rule (null simulations)."""
    o = ols(x, y)
    ok, fail = disc_rule(o["b"], o["r2"], disc_cal(x, o["r2"], n_cal))
    return o["b"], o["r2"], ok, fail


def allowance(G: float | None) -> dict:
    if G is None or not np.isfinite(G):
        return {}
    return {f"k{k}_H{H}": math.sqrt(1 + G / (k * k * H)) for k in C.KS for H in C.HS}


def residual_g(g: np.ndarray, x: np.ndarray, oc: np.ndarray, W: np.ndarray | None = None) -> dict:
    g, x, oc = (np.asarray(v, float) for v in (g, x, oc))
    o = ols(x, g)
    e1 = g - x
    ef = g - o["a"] - o["b"] * x
    s_oc = float((oc ** 2).sum())
    out = {"n": len(g), "G_etf": C.CASH_HOURS * float((g ** 2).sum()) / s_oc, "G_res": C.CASH_HOURS * float((e1 ** 2).sum()) / s_oc,
           "G_fit": C.CASH_HOURS * float((ef ** 2).sum()) / s_oc, "res_share": float((e1 ** 2).sum() / (g ** 2).sum()),
           "fit_share": float((ef ** 2).sum() / (g ** 2).sum())}
    if W is not None:
        so = W @ (oc ** 2)
        Ge, Gr = C.CASH_HOURS * (W @ (g ** 2)) / so, C.CASH_HOURS * (W @ (e1 ** 2)) / so
        sh = (W @ (e1 ** 2)) / (W @ (g ** 2))
        out |= {"G_etf_90": [C.q(Ge, 0.05), C.q(Ge, 0.95)], "G_res_90": [C.q(Gr, 0.05), C.q(Gr, 0.95)], "res_share_90": [C.q(sh, 0.05), C.q(sh, 0.95)]}
    out["allowance_etf"] = allowance(out["G_etf"])
    out["allowance_res"] = allowance(out["G_res"])
    out["allowance_fit"] = allowance(out["G_fit"])
    return out


# ============================================================================ OSA-GTRAIL-ETF
def gt_series(a: np.ndarray, b: np.ndarray, quarters: list[dict]) -> dict:
    """Per quarter G_next, G_trail, G_exp and the log errors (a, b: day arrays)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ca, cb = np.r_[0.0, np.cumsum(a)], np.r_[0.0, np.cumsum(b)]

    def G(i, j):
        return C.CASH_HOURS * (ca[j] - ca[i]) / (cb[j] - cb[i])

    gn = np.array([G(q["i0"], q["i1"]) for q in quarters])
    gt = np.array([G(q["t0"], q["i0"]) for q in quarters])
    gx = np.array([G(0, q["i0"]) for q in quarters])
    return {"q": [q["q"] for q in quarters], "G_next": gn, "G_trail": gt, "G_exp": gx, "e_trail": np.log(gn / gt), "e_exp": np.log(gn / gx)}


def _tq(p: float, df: int) -> float:
    from scipy import stats as S

    return float(S.t.ppf(p, df))


def _tcdf(t: float, df: int) -> float:
    from scipy import stats as S

    return float(S.t.cdf(t, df))


def gt_test(e_trail: np.ndarray, e_exp: np.ndarray, bias: float = 0.0, lag: int = C.GT_LAG, min_q: int = C.GT_MIN_Q) -> dict:
    et, ex = np.asarray(e_trail, float), np.asarray(e_exp, float)
    n = len(et)
    if n < min_q:
        return {"n_q": int(n), "pass": False, "fail": False, "verdict": "inconclusive", "why": f"{n} quarters < {min_q}"}
    raw = float(et.mean())
    m = raw - bias
    se = math.sqrt(C.nw_lrv(et, lag) / n)
    tq = _tq(0.95, n - 1)
    lo, hi = m - tq * se, m + tq * se
    band_in = bool(lo >= C.GT_BAND[0] and hi <= C.GT_BAND[1])
    band_out = bool(hi < C.GT_BAND[0] or lo > C.GT_BAND[1])
    d = et ** 2 - ex ** 2
    md = float(d.mean())
    sd = math.sqrt(C.nw_lrv(d, lag) / n)
    tdm = md / sd if sd > 0 else float("nan")
    p_dm = _tcdf(tdm, n - 1) if np.isfinite(tdm) else float("nan")
    msle_t, msle_x = float((et ** 2).mean()), float((ex ** 2).mean())
    ok = bool(band_in and msle_t < msle_x and np.isfinite(p_dm) and p_dm < C.GT_DM_ALPHA)
    from scipy import stats as S

    p_band = float(max(S.t.sf((m - C.GT_BAND[0]) / se, n - 1), S.t.cdf((m - C.GT_BAND[1]) / se, n - 1))) if se > 0 else float("nan")
    return {"n_q": int(n), "mean_e_trail_raw": raw, "bias": bias, "mean_e_trail": m, "se_nw": se, "ci90": [lo, hi], "ratio_ci90": [math.exp(lo), math.exp(hi)],
            "band_in": band_in, "band_out": band_out, "mean_e_exp": float(ex.mean()), "msle_trail": msle_t, "msle_exp": msle_x,
            "dm_mean_d": md, "dm_se": sd, "dm_t": tdm, "p_dm": p_dm, "p_band_tost": p_band,
            "p_decisive": max(p_band, p_dm) if np.isfinite(p_band) and np.isfinite(p_dm) else None, "pass": ok, "fail": band_out,
            "verdict": "supports" if ok else ("contradicts" if band_out else "inconclusive")}
