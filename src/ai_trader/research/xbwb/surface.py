"""XBWB surfaces (registered design: research/hypotheses_pending/XBWB.yaml, commit 1124aba).

A smile is a dict {kind, T, F?, params} evaluated by iv(smile, k) with k = ln(K / F):
  'svi'  : raw SVI in total variance w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sig^2)), iv = sqrt(w / T)  (BTC prints)
  'q3'   : the OPTX 3-point smile (atm / rr25 / bf25 at the tenor) as a quadratic in x = k / sqrt(T), EXTRAPOLATED beyond
           the 25-delta anchors (registered for ETH) or flat ('q3flat', variant), vols bounded to [0.5, 3] x ATM
  'spx'  : sigma(u) = max(s0 + b u + c u^2, 0.04), u = k / sqrt(T), c = |b| / 2 (or 0)
Black-76 with r = 0 throughout (prices per 1 unit of underlying, same units as F).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri

YEAR = 365.0


# ====================================================================== Black-76 (vectorised)
def b76(F, K, s, T, cp):
    """cp: +1 call, -1 put (array or scalar)."""
    F, K, s, T, cp = (np.asarray(a, float) for a in (F, K, s, T, cp))
    v = np.maximum(s * np.sqrt(np.maximum(T, 1e-10)), 1e-10)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    return np.where(cp > 0, call, put)


def b76_delta(F, K, s, T, cp):
    F, K, s, T, cp = (np.asarray(a, float) for a in (F, K, s, T, cp))
    v = np.maximum(s * np.sqrt(np.maximum(T, 1e-10)), 1e-10)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return np.where(cp > 0, ndtr(d1), ndtr(d1) - 1.0)


def implied_vol(price, F, K, T, cp, lo=0.01, hi=5.0, it=60):
    """Vectorised bisection."""
    price, F, K, T, cp = np.broadcast_arrays(*(np.asarray(a, float) for a in (price, F, K, T, cp)))
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(it):
        m = 0.5 * (a + b)
        p = b76(F, K, m, T, cp)
        up = p > price
        b = np.where(up, m, b)
        a = np.where(up, a, m)
    return 0.5 * (a + b)


# ====================================================================== smile evaluation
def iv(sm: dict, k):
    k = np.asarray(k, float)
    T = sm["T"]
    if sm["kind"] == "svi":
        a, b, rho, m, sig = sm["p"]
        w = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig * sig))
        return np.sqrt(np.maximum(w, 1e-6) / T)
    if sm["kind"] in ("q3", "q3flat"):
        p25, atm, c25 = sm["pts"]
        xp, xc = sm["xp"], sm["xc"]
        x = k / math.sqrt(T)
        if sm["kind"] == "q3flat":
            x = np.clip(x, xp, xc)
        L0 = x * (x - xc) / (xp * (xp - xc))
        L1 = (x - xp) * (x - xc) / (xp * xc)
        L2 = (x - xp) * x / ((xc - xp) * xc)
        v = p25 * L0 + atm * L1 + c25 * L2
        return np.clip(v, 0.5 * atm, 3.0 * atm)
    if sm["kind"] == "spx":
        u = k / math.sqrt(T)
        return np.maximum(sm["s0"] + sm["b"] * u + sm["c"] * u * u, 0.04)
    raise ValueError(sm["kind"])


def strike_for_delta(sm: dict, F: float, delta: float, cp: int = -1) -> float:
    """Strike K whose Black-76 forward delta on the smile equals `delta` (put delta < 0). Scans k from ATM outward and
    takes the FIRST crossing (the root nearest the money), so a steep or non-monotone wing cannot return a spurious far
    root; refined by brentq on that bracket."""
    T = sm["T"]
    if cp < 0:
        ks = np.arange(0.3, -3.5, -0.005)
    else:
        ks = np.arange(-0.3, 3.5, 0.005)
    d = b76_delta(1.0, np.exp(ks), iv(sm, ks), T, cp)
    hit = np.flatnonzero((d >= delta) if cp < 0 else (d <= delta))
    if len(hit) == 0 or hit[0] == 0:
        return float("nan")
    j = int(hit[0])

    def f(k):
        return float(b76_delta(1.0, math.exp(k), float(iv(sm, k)), T, cp)) - delta
    try:
        k = optimize.brentq(f, float(ks[j - 1]), float(ks[j]), xtol=1e-7)
    except ValueError:
        k = float(ks[j])
    return F * math.exp(k)


def price(sm: dict, F, K, T, cp):
    """Price with the smile's shape at the CURRENT forward F (sticky moneyness) and time T (the smile's T is used for the
    shape; total variance is rescaled to T)."""
    K = np.asarray(K, float)
    k = np.log(K / F)
    s = iv(sm, k)
    return b76(F, K, s, T, cp), s


# ====================================================================== SVI fit (BTC prints)
def fit_svi(k: np.ndarray, ivs: np.ndarray, T: float, wts: np.ndarray) -> dict | None:
    w = ivs ** 2 * T
    if len(k) < 5 or not np.all(np.isfinite(w)):
        return None
    wmin = float(w.min())
    x0 = [max(wmin * 0.8, 1e-4), 0.1, -0.3, 0.0, 0.1]
    lb = [-0.5 * float(w.max()), 1e-4, -0.999, -1.5, 1e-3]
    ub = [float(w.max()) * 2, 5.0, 0.999, 1.5, 3.0]

    def res(p):
        a, b, rho, m, sig = p
        mod = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig * sig))
        return (mod - w) * np.sqrt(wts)
    try:
        r = optimize.least_squares(res, x0, bounds=(lb, ub), max_nfev=400)
    except Exception:
        return None
    a, b, rho, m, sig = r.x
    if a + b * sig * math.sqrt(1 - rho * rho) < 0:        # w_min >= 0
        return None
    rmse = float(np.sqrt(np.mean((np.sqrt(np.maximum(w + r.fun / np.sqrt(wts), 1e-8) / T) - ivs) ** 2)))
    return {"kind": "svi", "T": T, "p": [float(a), float(b), float(rho), float(m), float(sig)], "n": int(len(k)), "rmse": rmse}


# ====================================================================== OPTX 3-point smile (ETH, BTC fallback)
TENORS = (7.0, 30.0, 90.0)


def q3_smile(fit: dict, t_days: float, flat: bool = False) -> dict:
    pts = []
    for Tn in TENORS:
        a, rr, bf = fit[f"atm_{int(Tn)}"], fit[f"rr25_{int(Tn)}"], fit[f"bf25_{int(Tn)}"]
        pts.append((a + bf - rr / 2, a, a + bf + rr / 2))
    pts = np.asarray(pts)
    t = min(max(t_days, TENORS[0]), TENORS[-1])
    j = 0 if t <= TENORS[1] else 1
    t0, t1 = TENORS[j], TENORS[j + 1]
    wgt = (t - t0) / (t1 - t0)
    tv = (1 - wgt) * pts[j] ** 2 * t0 + wgt * pts[j + 1] ** 2 * t1
    v = np.sqrt(np.maximum(tv / t, 1e-8))            # beyond 90 d: flat vol at the 90 d level (OPTX rule)
    T = t_days / YEAR
    Ta = t / YEAR
    xp = math.log(_k_delta(1.0, v[0], Ta, -0.25)) / math.sqrt(Ta)
    xc = math.log(_k_delta(1.0, v[2], Ta, 0.25, cp=1)) / math.sqrt(Ta)
    # anchors are in x = k / sqrt(T_anchor); re-express for the smile's own T
    r = math.sqrt(Ta / T)
    return {"kind": "q3flat" if flat else "q3", "T": T, "pts": (float(v[0]), float(v[1]), float(v[2])), "xp": xp * r, "xc": xc * r}


def _k_delta(F, s, T, delta, cp=-1):
    d1 = float(ndtri(delta if cp > 0 else delta + 1.0))
    return F * math.exp(-d1 * s * math.sqrt(T) + 0.5 * s * s * T)


# ====================================================================== var-swap and BKM skewness of a smile
def moments(sm: dict, T: float, n: int = 600) -> tuple[float, float]:
    """(var-swap variance (annualised), BKM risk-neutral skewness) of the T-horizon log return implied by the smile
    (F = 1, r = 0)."""
    s_atm = float(iv(sm, 0.0))
    sd = max(s_atm, 0.05) * math.sqrt(T)
    k = np.linspace(-9 * sd, 6 * sd, n)
    K = np.exp(k)
    s = iv(sm, k)
    put = b76(1.0, K, s, T, -1)
    call = b76(1.0, K, s, T, 1)
    Q = np.where(K < 1.0, put, call)
    dK = np.gradient(K)
    vs = 2.0 / T * np.sum(Q / K ** 2 * dK)
    lk = np.log(K)                                    # ln(K/S), S = F = 1
    wV = 2 * (1 - lk) / K ** 2
    wV = np.where(K < 1, 2 * (1 + (-lk)) / K ** 2, wV)
    wW = np.where(K >= 1, (6 * lk - 3 * lk ** 2) / K ** 2, -(6 * (-lk) + 3 * lk ** 2) / K ** 2)
    wX = np.where(K >= 1, (12 * lk ** 2 - 4 * lk ** 3) / K ** 2, (12 * lk ** 2 + 4 * (-lk) ** 3) / K ** 2)
    V = np.sum(wV * Q * dK)
    W = np.sum(wW * Q * dK)
    X = np.sum(wX * Q * dK)
    mu = -V / 2 - W / 6 - X / 24
    var = V - mu * mu
    skew = (W - 3 * mu * V + 2 * mu ** 3) / var ** 1.5 if var > 0 else float("nan")
    return float(vs), float(skew)


def spx_smile(s0: float, b: float, T: float, c_mode: str = "half") -> dict:
    return {"kind": "spx", "T": T, "s0": s0, "b": b, "c": (abs(b) / 2 if c_mode == "half" else 0.0)}


def calib_tenor_s0(vs_target: float, b: float, T: float, c_mode: str = "half") -> float:
    """s0 such that the model var-swap at T equals vs_target (annualised variance)."""
    def f(s0):
        return moments(spx_smile(s0, b, T, c_mode), T)[0] - vs_target
    lo, hi = 0.02, 3.0
    try:
        return optimize.brentq(f, lo, hi, xtol=1e-5)
    except ValueError:
        return float("nan")


def calib_spx_day(vix: float, vix3m: float, vix6m: float, skew_idx: float, c_mode: str = "half") -> dict:
    """b and s0(30 d) from VIX and SKEW; s0(93 d), s0(184 d) from VIX3M / VIX6M given b. Returns dict with flags."""
    T30, T93, T184 = 30 / YEAR, 93 / YEAR, 184 / YEAR
    S_target = (100.0 - skew_idx) / 10.0
    vs30 = (vix / 100) ** 2

    def skew_of(b):
        s0 = calib_tenor_s0(vs30, b, T30, c_mode)
        if not np.isfinite(s0):
            return float("nan"), s0
        return moments(spx_smile(s0, b, T30, c_mode), T30)[1], s0
    blo, bhi = -0.6, 0.0
    slo, _ = skew_of(blo)
    shi, _ = skew_of(bhi)
    clamped = False
    if not (np.isfinite(slo) and np.isfinite(shi)):
        return {"ok": False}
    if (slo - S_target) * (shi - S_target) > 0:       # no root in range: clamp to the nearer end
        b = blo if abs(slo - S_target) < abs(shi - S_target) else bhi
        clamped = True
    else:
        b = optimize.brentq(lambda x: skew_of(x)[0] - S_target, blo, bhi, xtol=1e-4)
    s30 = calib_tenor_s0(vs30, b, T30, c_mode)
    s93 = calib_tenor_s0((vix3m / 100) ** 2, b, T93, c_mode)
    s184 = calib_tenor_s0((vix6m / 100) ** 2, b, T184, c_mode)
    return {"ok": bool(np.isfinite(s30) and np.isfinite(s93) and np.isfinite(s184)), "b": float(b), "s30": s30, "s93": s93,
            "s184": s184, "clamped": clamped, "skew_target": S_target}


def spx_s0_at(row: dict, t_days: float) -> float:
    """s0 at t_days by linear total-variance interpolation between 93 and 184 d (30-93 below, flat beyond 184 d)."""
    pts = [(30.0, row["s30"]), (93.0, row["s93"]), (184.0, row["s184"])]
    if t_days >= 184:
        return row["s184"]
    if t_days <= 30:
        return row["s30"]
    for (t0, s0), (t1, s1) in zip(pts[:-1], pts[1:], strict=True):
        if t0 <= t_days <= t1:
            w = (t_days - t0) / (t1 - t0)
            tv = (1 - w) * s0 * s0 * t0 + w * s1 * s1 * t1
            return math.sqrt(tv / t_days)
    return row["s184"]


def calib_to_moments(vs: float, sk: float, T: float, c_mode: str = "half") -> dict | None:
    """Model-trust check: the SPX-form smile at horizon T matching a given var-swap and BKM skewness."""
    if not (np.isfinite(vs) and np.isfinite(sk) and vs > 0):
        return None
    def skew_of(b):
        s0 = calib_tenor_s0(vs, b, T, c_mode)
        if not np.isfinite(s0):
            return float("nan"), s0
        return moments(spx_smile(s0, b, T, c_mode), T)[1], s0
    blo, bhi = -1.5, 0.5
    slo, _ = skew_of(blo)
    shi, _ = skew_of(bhi)
    if not (np.isfinite(slo) and np.isfinite(shi)):
        return None
    if (slo - sk) * (shi - sk) > 0:
        b = blo if abs(slo - sk) < abs(shi - sk) else bhi
    else:
        try:
            b = optimize.brentq(lambda x: skew_of(x)[0] - sk, blo, bhi, xtol=1e-4)
        except ValueError:
            return None
    s0 = calib_tenor_s0(vs, b, T, c_mode)
    if not np.isfinite(s0):
        return None
    return spx_smile(s0, b, T, c_mode)
