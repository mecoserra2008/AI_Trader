"""Analytic first-passage baselines (no fitting beyond the window Student-t of NNX's B0).

All distances are in log price; V is the variance of the log price over the window (sig_h^2 for barrier k * sig_h, so
x = d / sqrt(V) = k).

1. Driftless Brownian motion, continuous monitoring (reflection principle):
       P(max_{s <= h} W_s >= d) = 2 (1 - Phi(d / sqrt(V)))                    one-sided touch
       P(sup_{s <= h} |W_s| < a) = sum_n (-1)^n [Phi((2n+1) a / sqrt V) - Phi((2n-1) a / sqrt V)]   two-sided band, no exit
       P(up first | exit) = 1/2 for a symmetric band (any V)
   With a deterministic variance profile inside the window (time change) the same formulas hold with V = cumulative
   variance to the horizon, so intraday seasonality enters only through V(t).
2. Student-t scale mixture ("fat-tail" baseline): the whole window's variance is multiplied by c^2 W, W ~ InvGamma(nu/2,
   nu/2), so the window return is c * t_nu (B0's distribution) and, conditional on W, the path is a time-changed BM. Then
       P(touch d) = 2 P(c t_nu >= d) = 2 sf_t(d / (c sqrt V), nu)                (reflection survives the mixture)
   and the band probabilities are the BM ones averaged over W (quantile quadrature, M nodes).
3. Monte Carlo check of 2 (and of the alternative "iid fat-tailed increments" model, which aggregates to a Gaussian):
   n steps per window with a Brownian-bridge crossing correction inside each step.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

M_NODES = 400


def p_touch_bm(x) -> np.ndarray:
    """One-sided touch probability for standardised distance x = d / sqrt(V) >= 0."""
    return np.minimum(1.0, 2.0 * stats.norm.sf(np.asarray(x, dtype=float)))


def p_touch_t(x, nu: float, c: float) -> np.ndarray:
    return np.minimum(1.0, 2.0 * stats.t.sf(np.asarray(x, dtype=float) / c, nu))


def p_noexit_bm(y, n_terms: int = 60) -> np.ndarray:
    """P(sup |W| < a over the window), y = a / sqrt(V) (image series; accurate for every y > 0)."""
    y = np.asarray(y, dtype=float)
    n = np.arange(-n_terms, n_terms + 1)
    sh = (1,) * y.ndim + (len(n),)
    nn = n.reshape(sh)
    yy = y[..., None]
    terms = (-1.0) ** nn * (stats.norm.cdf((2 * nn + 1) * yy) - stats.norm.cdf((2 * nn - 1) * yy))
    return np.clip(terms.sum(-1), 0.0, 1.0)


def w_nodes(nu: float, m: int = M_NODES) -> np.ndarray:
    """Quantile nodes of W ~ InvGamma(nu/2, scale nu/2) (E over W ~ mean over nodes)."""
    q = (np.arange(m) + 0.5) / m
    return stats.invgamma.ppf(q, a=nu / 2, scale=nu / 2)


def p_noexit_t(y, nu: float, c: float, m: int = M_NODES) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    w = w_nodes(nu, m)
    out = np.zeros_like(y)
    for wi in w:
        out += p_noexit_bm(y / (c * np.sqrt(wi)))
    return out / m


def p_touch_t_quad(x, nu: float, c: float, m: int = M_NODES) -> np.ndarray:
    """Quadrature version of p_touch_t (test that the reflection principle survives the mixture)."""
    x = np.asarray(x, dtype=float)
    w = w_nodes(nu, m)
    return np.mean([p_touch_bm(x / (c * np.sqrt(wi))) for wi in w], axis=0)


def p_upfirst_drift(d, mu, V, T: float = 1.0):
    """P(+d before -d | exit) for BM with drift mu per unit time and variance V/T per unit time, no time limit:
    logistic in 2 mu d / (V/T). (Used by the S3 drift head; the time limit is ignored at this order.)"""
    s2 = np.asarray(V, dtype=float) / T
    return 1.0 / (1.0 + np.exp(-2.0 * np.asarray(mu, dtype=float) * np.asarray(d, dtype=float) / s2))


def fit_t(z: np.ndarray, n_max: int = 300_000, seed: int = 0) -> dict:
    """Zero-location Student-t MLE (B0's form) on standardised window returns; nu floored at 2.1."""
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) > n_max:
        z = np.random.default_rng(seed).choice(z, n_max, replace=False)
    nu, _, c = stats.t.fit(z, floc=0.0)
    nu = max(float(nu), 2.1)
    return {"nu": nu, "c": float(c), "n": int(len(z)), "mean_z2": float(np.mean(z * z)),
            "sd_implied": float(c * np.sqrt(nu / (nu - 2)))}


def mc_touch(ks, nu: float, c: float, *, mode: str = "mixture", n_paths: int = 200_000, n_steps: int = 96,
             seed: int = 0, chunk: int = 20_000) -> dict:
    """Monte Carlo touch / band-exit probabilities for barriers k (in units of the window sd scale c * sqrt(V)/c).

    mode 'mixture': per path variance c^2 W (W inverse gamma), Gaussian steps (the analytic model 2).
    mode 'iid':     iid Student-t steps scaled to total variance c^2 nu/(nu-2) (fat tails per step only).
    Steps use a Brownian-bridge crossing correction. Returns P(touch +k), P(exit band +-k), P(up first | exit)."""
    rng = np.random.default_rng(seed)
    ks = np.asarray(ks, dtype=float)
    hit_up = np.zeros(len(ks))
    exit_ = np.zeros(len(ks))
    upfirst = np.zeros(len(ks))
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        if mode == "mixture":
            w = stats.invgamma.rvs(a=nu / 2, scale=nu / 2, size=n, random_state=rng)
            sd_step = c * np.sqrt(w / n_steps)
            inc = rng.standard_normal((n, n_steps)) * sd_step[:, None]
            var_step = (sd_step ** 2)[:, None]
        else:
            tv = c * c * nu / (nu - 2)
            inc = stats.t.rvs(nu, size=(n, n_steps), random_state=rng) * np.sqrt(tv / n_steps / (nu / (nu - 2)))
            var_step = np.full((n, 1), tv / n_steps)
        x = np.concatenate([np.zeros((n, 1)), np.cumsum(inc, axis=1)], axis=1)
        x0, x1 = x[:, :-1], x[:, 1:]
        u = rng.random((n, n_steps))
        u2 = rng.random((n, n_steps))
        for i, k in enumerate(ks):
            # crossing of +k inside a step: endpoint above, or bridge max above with prob exp(-2 (k-x0)(k-x1)/var)
            pu = np.where((x0 >= k) | (x1 >= k), 1.0, np.exp(-2 * np.maximum(k - x0, 0) * np.maximum(k - x1, 0) / var_step))
            pd = np.where((x0 <= -k) | (x1 <= -k), 1.0, np.exp(-2 * np.maximum(k + x0, 0) * np.maximum(k + x1, 0) / var_step))
            cu = u < pu
            cd = u2 < pd
            fu = np.where(cu.any(1), cu.argmax(1), n_steps)
            fd = np.where(cd.any(1), cd.argmax(1), n_steps)
            hit_up[i] += (fu < n_steps).sum()
            ex = (fu < n_steps) | (fd < n_steps)
            exit_[i] += ex.sum()
            # same step: split by a fair coin (symmetric model)
            same = ex & (fu == fd)
            upfirst[i] += ((fu < fd) & ex).sum() + 0.5 * same.sum()
        done += n
    return {"k": ks.tolist(), "touch_up": (hit_up / n_paths).tolist(), "exit": (exit_ / n_paths).tolist(),
            "upfirst_given_exit": (upfirst / np.maximum(exit_, 1)).tolist(), "n_paths": n_paths, "n_steps": n_steps,
            "mode": mode}
