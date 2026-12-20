"""SHMM statistics helpers: Newey-West means, Holm, cluster bootstrap, two-way FE OLS and Poisson (PPML) with two-way
clustered SEs (Cameron-Gelbach-Miller), deflated Sharpe, CSCV PBO, CVaR."""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats


def nw_mean(x: np.ndarray, lags: int) -> dict:
    """Mean with a Newey-West (Bartlett) standard error; one-sided p for mean > 0 and < 0."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else np.nan, "se": np.nan, "t": np.nan, "p_gt": np.nan, "p_lt": np.nan}
    m = x.mean()
    e = x - m
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0) / n)
    t = m / se if se > 0 else np.nan
    df = n - 1
    return {"n": n, "mean": float(m), "se": se, "t": float(t), "p_gt": float(stats.t.sf(t, df)) if np.isfinite(t) else np.nan,
            "p_lt": float(stats.t.cdf(t, df)) if np.isfinite(t) else np.nan}


def holm(ps: list[float]) -> list[float]:
    p = np.asarray(ps, dtype=float)
    m = len(p)
    order = np.argsort(np.where(np.isfinite(p), p, 2.0))
    adj = np.full(m, np.nan)
    run = 0.0
    for r, i in enumerate(order):
        if not np.isfinite(p[i]):
            continue
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def cluster_boot(values: np.ndarray, clusters: np.ndarray, stat, reps: int = 2000, seed: int = 20261220) -> np.ndarray:
    """Percentile bootstrap draws of stat(values subset) resampling whole clusters."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    idx_by = [np.flatnonzero(inv == k) for k in range(len(u))]
    out = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(0, len(u), len(u))
        ii = np.concatenate([idx_by[k] for k in pick])
        out[b] = stat(values[ii])
    return out


def demean2(X: np.ndarray, g1: np.ndarray, g2: np.ndarray, w: np.ndarray | None = None, tol: float = 1e-10, it: int = 500) -> np.ndarray:
    """Two-way (weighted) within transform by alternating projections; X is (n, k)."""
    X = np.array(X, dtype=float, copy=True)
    if X.ndim == 1:
        X = X[:, None]
    w = np.ones(len(X)) if w is None else w
    _, i1 = np.unique(g1, return_inverse=True)
    _, i2 = np.unique(g2, return_inverse=True)
    s1 = np.bincount(i1, weights=w)
    s2 = np.bincount(i2, weights=w)
    for _ in range(it):
        old = X.copy()
        for c in range(X.shape[1]):
            X[:, c] -= (np.bincount(i1, weights=w * X[:, c]) / s1)[i1]
            X[:, c] -= (np.bincount(i2, weights=w * X[:, c]) / s2)[i2]
        if np.max(np.abs(X - old)) < tol * (1 + np.max(np.abs(old))):
            break
    return X


def _meat(S: np.ndarray, g: np.ndarray) -> np.ndarray:
    _, ig = np.unique(g, return_inverse=True)
    G = np.zeros((ig.max() + 1, S.shape[1]))
    np.add.at(G, ig, S)
    return G.T @ G


def cgm_vcov(bread_inv: np.ndarray, scores: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Two-way clustered sandwich V = B (M1 + M2 - M12) B with small-sample factors G/(G-1) per dimension."""
    g12 = np.array([f"{a}|{b}" for a, b in zip(g1, g2)])
    out = np.zeros_like(bread_inv)
    for g, sign in ((g1, 1), (g2, 1), (g12, -1)):
        G = len(np.unique(g))
        c = G / (G - 1) if G > 1 else 1.0
        out += sign * c * (bread_inv @ _meat(scores, g) @ bread_inv)
    # eigen-fix if not PSD
    ev, evec = np.linalg.eigh(out)
    if (ev < 0).any():
        out = evec @ np.diag(np.maximum(ev, 0)) @ evec.T
    return out


def fe_ols(y: np.ndarray, X: np.ndarray, g1: np.ndarray, g2: np.ndarray, names: list[str]) -> dict:
    Z = demean2(np.column_stack([y, X]), g1, g2)
    yt, Xt = Z[:, 0], Z[:, 1:]
    XtX_inv = np.linalg.inv(Xt.T @ Xt)
    b = XtX_inv @ Xt.T @ yt
    e = yt - Xt @ b
    V = cgm_vcov(XtX_inv, Xt * e[:, None], g1, g2)
    se = np.sqrt(np.diag(V))
    out = {"n": int(len(y)), "n_g1": int(len(np.unique(g1))), "n_g2": int(len(np.unique(g2)))}
    for k, nm in enumerate(names):
        t = b[k] / se[k]
        dfm = min(out["n_g1"], out["n_g2"]) - 1
        out[nm] = {"b": float(b[k]), "se": float(se[k]), "t": float(t), "p_lt": float(stats.t.cdf(t, dfm)), "p_gt": float(stats.t.sf(t, dfm))}
    r2w = 1 - (e @ e) / (yt @ yt) if yt @ yt > 0 else np.nan
    out["r2_within"] = float(r2w)
    return out


def ppml_fe(y: np.ndarray, X: np.ndarray, g1: np.ndarray, g2: np.ndarray | None, names: list[str], it: int = 200) -> dict:
    """Poisson pseudo-ML with one- or two-way fixed effects (IRLS with weighted alternating projections, ppmlhdfe-style);
    groups whose outcome is always zero are dropped. Two-way clustered (g1 x g2) or one-way (g1) sandwich SEs."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    keep = np.ones(len(y), dtype=bool)
    for g in [g1] + ([g2] if g2 is not None else []):
        _, ig = np.unique(g, return_inverse=True)
        tot = np.bincount(ig, weights=y)
        keep &= tot[ig] > 0
    y, X, g1 = y[keep], X[keep], g1[keep]
    g2 = g2[keep] if g2 is not None else np.zeros(len(y), dtype=int)
    mu = np.full(len(y), max(y.mean(), 1e-3))
    eta = np.log(mu)
    b = np.zeros(X.shape[1])
    for _ in range(it):
        z = eta + (y - mu) / mu
        Z = demean2(np.column_stack([z, X]), g1, g2, w=mu)
        zt, Xt = Z[:, 0], Z[:, 1:]
        W = mu
        A = (Xt * W[:, None]).T @ Xt
        b_new = np.linalg.solve(A, (Xt * W[:, None]).T @ zt)
        resid = zt - Xt @ b_new
        eta_new = z - resid
        mu_new = np.exp(np.clip(eta_new, -30, 30))
        done = np.max(np.abs(b_new - b)) < 1e-8
        b, eta, mu = b_new, eta_new, mu_new
        if done:
            break
    Z = demean2(X, g1, g2, w=mu)
    A_inv = np.linalg.inv((Z * mu[:, None]).T @ Z)
    S = Z * (y - mu)[:, None]
    two = len(np.unique(g2)) > 1
    V = cgm_vcov(A_inv, S, g1, g2) if two else A_inv @ _meat(S, g1) @ A_inv * (len(np.unique(g1)) / (len(np.unique(g1)) - 1))
    se = np.sqrt(np.diag(V))
    out = {"n": int(len(y)), "n_dropped": int((~keep).sum()), "events": float(y.sum())}
    G = min(len(np.unique(g1)), len(np.unique(g2)) if two else 10 ** 9) - 1
    for k, nm in enumerate(names):
        t = b[k] / se[k]
        out[nm] = {"b": float(b[k]), "se": float(se[k]), "t": float(t), "p_lt": float(stats.t.cdf(t, G)), "p_gt": float(stats.t.sf(t, G))}
    return out


def cvar(loss: np.ndarray, a: float = 0.95) -> float:
    """CVaR_a of a loss sample (mean of the worst 1 - a share)."""
    x = np.sort(np.asarray(loss, dtype=float))[::-1]
    k = max(1, int(math.ceil((1 - a) * len(x) - 1e-9)))
    return float(x[:k].mean())


def max_dd(pnl: np.ndarray) -> float:
    c = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float(np.max(peak - c)) if len(c) else 0.0


def deflated_sharpe(r: np.ndarray, sr_trials: np.ndarray) -> dict:
    """Bailey & Lopez de Prado (2014): P(SR* > SR0) with SR0 the expected max of N trial Sharpes (per-period units)."""
    r = np.asarray(r, dtype=float)
    T = len(r)
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else 0.0
    sk = float(stats.skew(r))
    ku = float(stats.kurtosis(r, fisher=False))
    N = len(sr_trials)
    v = np.var(sr_trials, ddof=1) if N > 1 else 0.0
    emc = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / N) + emc * stats.norm.ppf(1 - 1 / (N * math.e))) if N > 1 else 0.0
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    z = (sr - sr0) * math.sqrt(T - 1) / den
    return {"sr": float(sr), "sr0": float(sr0), "T": T, "N": N, "skew": sk, "kurt": ku, "dsr": float(stats.norm.cdf(z))}


def pbo_cscv(M: np.ndarray, score, S: int = 16) -> dict:
    """CSCV probability of backtest overfitting. M: (T, N) per-period P&L of N configs; score(M_sub) -> (N,) values."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    lam = []
    for comb in itertools.combinations(range(S), S // 2):
        tr = np.concatenate([blocks[i] for i in comb])
        te = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        s_tr, s_te = score(M[tr]), score(M[te])
        best = int(np.argmax(s_tr))
        rk = stats.rankdata(s_te)[best] / (N + 1)
        lam.append(math.log(rk / (1 - rk)))
    lam = np.array(lam)
    return {"pbo": float((lam <= 0).mean()), "n_comb": len(lam), "lambda_median": float(np.median(lam))}
