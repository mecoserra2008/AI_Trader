"""JUMPX statistics helpers: week-clustered means / sign tests, clustered logit / OLS, Holm, cluster bootstrap, pinball,
grouped purged folds by calendar week. Pure functions (unit-tested in tests/test_jumpx.py)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN kept as NaN and not counted)."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    order = ok[np.argsort(p[ok])]
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out.tolist()


def cluster_mean(y: np.ndarray, g: np.ndarray, mu0: float = 0.0) -> dict:
    """Mean of y with a cluster-robust (CR1) standard error; z vs mu0 and one-sided p for mean > mu0 / < mu0."""
    y = np.asarray(y, dtype=float)
    m = np.isfinite(y)
    y, g = y[m], np.asarray(g)[m]
    n = len(y)
    if n < 3:
        return {"n": int(n), "mean": float(np.mean(y)) if n else float("nan"), "se": float("nan"), "z": float("nan"),
                "p_gt": float("nan"), "p_lt": float("nan"), "G": 0}
    mu = float(np.mean(y))
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max() + 1)
    s = np.bincount(inv, weights=y - mu)
    se = math.sqrt(float(np.sum(s * s)) * G / max(G - 1, 1)) / n
    z = (mu - mu0) / se if se > 0 else float("nan")
    return {"n": int(n), "mean": mu, "se": se, "z": z, "p_gt": float(stats.norm.sf(z)) if np.isfinite(z) else float("nan"),
            "p_lt": float(stats.norm.cdf(z)) if np.isfinite(z) else float("nan"), "G": G}


def cluster_sign(r: np.ndarray, g: np.ndarray) -> dict:
    """Clustered sign test of median > 0: mean of 1{r > 0} (ties dropped) vs 0.5 with CR1 SE."""
    r = np.asarray(r, dtype=float)
    m = np.isfinite(r) & (r != 0)
    out = cluster_mean((r[m] > 0).astype(float), np.asarray(g)[m], 0.5)
    out["median"] = float(np.median(r[np.isfinite(r)])) if np.isfinite(r).any() else float("nan")
    return out


def clustered_fit(y: np.ndarray, X: np.ndarray, g: np.ndarray, names: list[str], kind: str = "logit") -> dict:
    """statsmodels Logit / OLS with week-clustered SEs; returns coef, se, z and two-sided p per name."""
    import statsmodels.api as sm

    y = np.asarray(y, dtype=float)
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, g = y[m], X[m], np.asarray(g)[m]
    Xc = sm.add_constant(X, has_constant="add")
    _, gi = np.unique(g, return_inverse=True)
    try:
        mod = sm.Logit(y, Xc) if kind == "logit" else sm.OLS(y, Xc)
        res = mod.fit(disp=0, cov_type="cluster", cov_kwds={"groups": gi}) if kind == "logit" else \
            mod.fit(cov_type="cluster", cov_kwds={"groups": gi})
    except Exception as e:  # noqa: BLE001 - separation etc., reported
        return {"error": repr(e), "n": len(y)}
    out = {"n": len(y), "G": int(gi.max() + 1), "coef": {}, "cov": res.cov_params().tolist(), "names": ["const", *names]}
    for i, nm in enumerate(["const", *names]):
        b, se = float(res.params[i]), float(res.bse[i])
        z = b / se if se > 0 else float("nan")
        out["coef"][nm] = {"b": b, "se": se, "z": z, "p2": float(2 * stats.norm.sf(abs(z))), "p_gt": float(stats.norm.sf(z)),
                           "p_lt": float(stats.norm.cdf(z))}
    return out


def wald_sum(fit: dict, terms: list[str]) -> dict:
    """Linear combination sum(beta_terms) with its clustered SE (from the fit's covariance)."""
    names = fit["names"]
    cov = np.asarray(fit["cov"])
    w = np.zeros(len(names))
    for t in terms:
        w[names.index(t)] = 1.0
    b = float(sum(fit["coef"][t]["b"] for t in terms))
    se = math.sqrt(float(w @ cov @ w))
    z = b / se if se > 0 else float("nan")
    return {"b": b, "se": se, "z": z, "p2": float(2 * stats.norm.sf(abs(z))), "p_gt": float(stats.norm.sf(z)), "p_lt": float(stats.norm.cdf(z))}


def cluster_bootstrap(stat, data: dict[str, np.ndarray], g: np.ndarray, reps: int = 2000, seed: int = 7) -> np.ndarray:
    """Statistic recomputed on week-resampled data (clusters drawn with replacement)."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(g, return_inverse=True)
    idx_by = [np.flatnonzero(inv == k) for k in range(len(u))]
    out = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(0, len(u), len(u))
        ii = np.concatenate([idx_by[k] for k in pick])
        out[b] = stat({k: v[ii] for k, v in data.items()})
    return out


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def week_folds(weeks: np.ndarray, t0: np.ndarray, k: int = 5, purge_ms: int = 3 * 86_400_000) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous blocks of calendar weeks (no weekend straddles folds); training rows with t0 within purge_ms of the test
    block's time span are dropped (outcome windows <= ~2.5 days)."""
    uw = np.unique(weeks)
    blocks = np.array_split(uw, k)
    out = []
    for b in blocks:
        te = np.isin(weeks, b)
        lo, hi = t0[te].min(), t0[te].max()
        tr = (~te) & ((t0 < lo - purge_ms) | (t0 > hi + purge_ms))
        out.append((np.flatnonzero(tr), np.flatnonzero(te)))
    return out


def smooth_qr(y: np.ndarray, X: np.ndarray, tau: float) -> np.ndarray:
    """Convolution-smoothed linear quantile regression (Gaussian kernel, He-Pan-Tan-Zhou 2021 'conquer'), fitted by
    L-BFGS; returns [intercept, betas]. Bandwidth h = MAD(y) x max(0.05, ((p + log n) / n) ** 0.4). As h -> 0 the
    estimator is the ordinary QR; used where the IRLS QuantReg does not converge in reasonable time (H-JUMPX-6)."""
    from scipy.optimize import minimize

    n, p = X.shape
    Z = np.column_stack([np.ones(n), X])
    mad = float(np.median(np.abs(y - np.median(y)))) or float(np.std(y)) or 1.0
    h = mad * max(0.05, ((p + math.log(n)) / n) ** 0.4)
    b0 = np.zeros(p + 1)
    b0[0] = float(np.quantile(y, tau))

    def fg(b):
        r = y - Z @ b
        u = r / h
        # smoothed check loss: E_K[rho_tau(r - h e)] for e ~ N(0, 1)
        loss = r * (tau - stats.norm.cdf(-u)) + h * stats.norm.pdf(u)
        g = -(Z.T @ (tau - stats.norm.cdf(-u))) / n
        return float(loss.mean()), g

    res = minimize(fg, b0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-9})
    return res.x
