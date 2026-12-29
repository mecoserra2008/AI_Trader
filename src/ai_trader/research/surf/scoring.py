"""Scoring rules and forecast tests for SURF (log score, CRPS, PIT, Berkowitz, Kupiec / Christoffersen, DM, tick loss)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sst

DENS_FLOOR = 1e-6       # density floor (units of the log return) for every model's log score


def nw_lag(n: int, h: int) -> int:
    """max(h, floor(4 (n/100)^(2/9))): the horizon overlap or the Newey-West rule, whichever is larger."""
    return int(max(h, math.floor(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0))))


def nw_var_mean(d: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) variance of the sample mean of d."""
    n = len(d)
    u = d - d.mean()
    s = float(u @ u)
    for k in range(1, min(lag, n - 1) + 1):
        s += 2.0 * (1.0 - k / (lag + 1.0)) * float(u[k:] @ u[:-k])
    return s / n / n


def dm_one_sided(d: np.ndarray, h: int) -> dict:
    """Diebold-Mariano on score differences d (positive = the candidate is better), NW lag nw_lag(n, h), HLN factor;
    one-sided p for mean(d) > 0 and for mean(d) < 0 (t with n-1 df)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 20:
        return {"n": n, "mean": float("nan"), "t": float("nan"), "p_gt": float("nan"), "p_lt": float("nan"), "lag": None}
    lag = nw_lag(n, h)
    se = math.sqrt(max(nw_var_mean(d, lag), 1e-300))
    hh = min(h, n // 3)
    hln = math.sqrt(max((n + 1 - 2 * hh + hh * (hh - 1) / n) / n, 1e-9))
    t = float(d.mean() / se * hln)
    return {"n": n, "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "t": t, "p_gt": float(sst.t.sf(t, n - 1)),
            "p_lt": float(sst.t.cdf(t, n - 1)), "lag": lag, "d_over_sd": float(d.mean() / d.std(ddof=1))}


def t_unit_logpdf(z: np.ndarray, nu: float) -> np.ndarray:
    """log density of a unit-variance Student-t."""
    sc = math.sqrt((nu - 2.0) / nu)
    return sst.t.logpdf(z / sc, nu) - math.log(sc)


def t_unit_cdf(z: np.ndarray, nu: float) -> np.ndarray:
    return sst.t.cdf(z / math.sqrt((nu - 2.0) / nu), nu)


def t_unit_ppf(p: np.ndarray, nu: float) -> np.ndarray:
    return sst.t.ppf(p, nu) * math.sqrt((nu - 2.0) / nu)


def floor_log(logf: np.ndarray) -> np.ndarray:
    return np.maximum(logf, math.log(DENS_FLOOR))


def berkowitz(pit: np.ndarray) -> dict:
    """Berkowitz (2001) LR3: z = Phi^-1(PIT) ~ AR(1) with mean mu, var s2 vs iid N(0,1); chi2(3)."""
    u = np.clip(np.asarray(pit, float), 1e-6, 1 - 1e-6)
    u = u[np.isfinite(u)]
    z = sst.norm.ppf(u)
    n = len(z)
    if n < 20:
        return {"n": n, "lr3": float("nan"), "p": float("nan")}
    y, x = z[1:], z[:-1]
    X = np.column_stack([np.ones(n - 1), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = float(e @ e / (n - 1))
    ll1 = -0.5 * (n - 1) * (math.log(2 * math.pi * s2) + 1)
    ll0 = -0.5 * (n - 1) * math.log(2 * math.pi) - 0.5 * float(y @ y)
    lr = 2 * (ll1 - ll0)
    mu = b[0] / (1 - b[1]) if abs(b[1]) < 1 else float("nan")
    return {"n": n, "lr3": float(lr), "p": float(sst.chi2.sf(lr, 3)), "mean_z": float(z.mean()), "sd_z": float(z.std(ddof=1)),
            "rho": float(b[1]), "mu": float(mu)}


def pit_hist(pit: np.ndarray, bins: int = 10) -> dict:
    u = np.asarray(pit, float)
    u = u[np.isfinite(u)]
    c, _ = np.histogram(u, bins=bins, range=(0, 1))
    e = len(u) / bins
    chi = float(((c - e) ** 2 / e).sum()) if len(u) else float("nan")
    return {"counts": c.tolist(), "chi2": chi, "p": float(sst.chi2.sf(chi, bins - 1)) if len(u) else float("nan")}


def kupiec(hits: np.ndarray, alpha: float) -> dict:
    h = np.asarray(hits, bool)
    n, x = len(h), int(h.sum())
    if n == 0:
        return {"n": 0}
    ph = x / n

    def ll(p):
        p = min(max(p, 1e-12), 1 - 1e-12)
        return x * math.log(p) + (n - x) * math.log(1 - p)

    lr = -2 * (ll(alpha) - ll(ph))
    return {"n": n, "hits": x, "rate": ph, "alpha": alpha, "lr_pof": lr, "p_pof": float(sst.chi2.sf(lr, 1))}


def christoffersen(hits: np.ndarray, alpha: float) -> dict:
    h = np.asarray(hits, int)
    out = kupiec(h.astype(bool), alpha)
    if len(h) < 3:
        return out
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())

    def lg(p, k):
        return k * math.log(p) if k > 0 and p > 0 else 0.0

    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p1 = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    l0 = lg(1 - p1, n00 + n10) + lg(p1, n01 + n11)
    l1 = lg(1 - p01, n00) + lg(p01, n01) + lg(1 - p11, n10) + lg(p11, n11)
    lr_ind = max(-2 * (l0 - l1), 0.0)
    out.update({"lr_ind": lr_ind, "p_ind": float(sst.chi2.sf(lr_ind, 1)), "lr_cc": out["lr_pof"] + lr_ind,
                "p_cc": float(sst.chi2.sf(out["lr_pof"] + lr_ind, 2))})
    return out


def tick_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    return (alpha - (y < q).astype(float)) * (y - q)


def crps_grid(cdf: np.ndarray, grid: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS = integral (G(x) - 1{x >= y})^2 dx on per-row grids (n, m); trapezoid rule, with the cell that contains y split
    at y (G linearly interpolated there) so the indicator's jump is integrated exactly."""
    yy = y[:, None]
    x0, x1 = grid[:, :-1], grid[:, 1:]
    c0, c1 = cdf[:, :-1], cdf[:, 1:]
    below = x1 <= yy
    above = x0 >= yy
    lo = 0.5 * (c0 ** 2 + c1 ** 2) * (x1 - x0)
    hi = 0.5 * ((1 - c0) ** 2 + (1 - c1) ** 2) * (x1 - x0)
    w = np.clip((yy - x0) / (x1 - x0), 0.0, 1.0)
    cy = c0 + w * (c1 - c0)
    mid = 0.5 * (c0 ** 2 + cy ** 2) * (yy - x0) + 0.5 * ((1 - cy) ** 2 + (1 - c1) ** 2) * (x1 - yy)
    out = np.where(below, lo, np.where(above, hi, mid)).sum(axis=1)
    # mass outside the grid: y beyond the grid adds |y - edge| (G ~ 0 or 1 there)
    out = out + np.maximum(grid[:, 0] - y, 0.0) + np.maximum(y - grid[:, -1], 0.0)
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    ks = [k for k in p if np.isfinite(p[k])]
    order = sorted(ks, key=lambda k: p[k])
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def bh(p: dict[str, float]) -> dict[str, float]:
    ks = [k for k in p if np.isfinite(p[k])]
    order = sorted(ks, key=lambda k: p[k], reverse=True)
    m, out, run = len(order), {}, 1.0
    for i, k in enumerate(order):
        rank = m - i
        run = min(run, p[k] * m / rank)
        out[k] = min(run, 1.0)
    return out


def verdict_segment(est: float, p_dir: float, p_opp: float, alpha: float = 0.05) -> str:
    if not np.isfinite(est):
        return "inconclusive"
    if est > 0 and p_dir < alpha:
        return "supports"
    if est < 0 and p_opp < alpha:
        return "contradicts"
    return "inconclusive"


def block_verdict(is_v: str, ho_est: float, ho_p_dir: float, ho_p_opp: float, alpha: float = 0.05) -> str:
    """Protocol rule: supports iff IS supports and the HO keeps the sign with one-sided p < alpha; contradicts iff IS
    contradicts or the HO is significantly opposite; inconclusive otherwise."""
    if is_v == "contradicts" or (np.isfinite(ho_est) and ho_est < 0 and ho_p_opp < alpha):
        return "contradicts"
    if is_v == "supports" and np.isfinite(ho_est) and ho_est > 0 and ho_p_dir < alpha:
        return "supports"
    return "inconclusive"
