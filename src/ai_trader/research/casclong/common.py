"""CASCLONG statistics (pure functions): cluster-robust means and slopes, the matched random-long null, BH, MDE."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as st

SEED = 20261227
REPS = 1000


def cluster_mean(x: np.ndarray, g: np.ndarray) -> dict:
    """Mean of x with a CR1 cluster-robust SE (clusters g); t uses Student-t with G - 1 df. One-sided p for mean > 0."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, g = x[ok], np.asarray(g)[ok]
    n = len(x)
    if n < 5:
        return {"n": int(n)}
    mu = float(x.mean())
    e = x - mu
    _, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=e)
    G = len(s)
    var = (s @ s) / n ** 2 * (G / max(G - 1, 1))
    se = math.sqrt(var) if var > 0 else float("nan")
    t = mu / se if se and se > 0 else float("nan")
    df = max(G - 1, 1)
    return {"n": int(n), "clusters": int(G), "mean": mu, "se": se, "t": t, "p_gt0": float(st.t.sf(t, df)) if np.isfinite(t) else float("nan"),
            "p_lt0": float(st.t.cdf(t, df)) if np.isfinite(t) else float("nan"), "sd": float(x.std(ddof=1))}


def cluster_ols(y: np.ndarray, X: np.ndarray, g: np.ndarray) -> dict:
    """OLS with an intercept and CR1 cluster-robust SEs. Returns coefficients, SEs, t and one-sided p (coef > 0)."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float).reshape(len(y), -1)])
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, g = y[ok], X[ok], np.asarray(g)[ok]
    n, k = X.shape
    if n < k + 5:
        return {"n": int(n)}
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    S = np.zeros((G, k))
    np.add.at(S, inv, X * e[:, None])
    V = XtX @ (S.T @ S) @ XtX * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    t = b / se
    df = max(G - 1, 1)
    return {"n": int(n), "clusters": int(G), "coef": b.tolist(), "se": se.tolist(), "t": t.tolist(),
            "p_gt0": [float(st.t.sf(v, df)) for v in t], "r2": float(1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())))}


def bh(pvals: dict[str, float], q: float = 0.10) -> dict[str, bool]:
    """Benjamini-Hochberg at level q over the finite p-values; NaN p never rejects."""
    items = [(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    kmax = 0
    for i, (_, p) in enumerate(items, 1):
        if p <= q * i / m:
            kmax = i
    rej = {k: False for k in pvals}
    for i, (k, _) in enumerate(items, 1):
        rej[k] = i <= kmax
    return rej


def mde(n_clusters: int, sd: float = 1.0, alpha: float = 0.05, power: float = 0.80) -> float:
    """One-sided minimum detectable mean with n_clusters independent cluster means of sd `sd`."""
    if n_clusters <= 1:
        return float("nan")
    return (st.norm.ppf(1 - alpha) + st.norm.ppf(power)) * sd / math.sqrt(n_clusters)


def null_draws(ev_key: np.ndarray, pool_key: np.ndarray, pool_val: np.ndarray, reps: int = REPS, seed: int = SEED) -> dict:
    """Matched random-long null. Each event draws one pool observation with the same key (sym, segment, slot, vol
    tercile); `reps` replicates of the event-set mean. Events whose key has no pool are dropped from both sides.
    Returns the per-event expected null value (pool mean of its key), the replicate means and a keep mask."""
    rng = np.random.default_rng(seed)
    order = np.argsort(pool_key, kind="stable")
    pk, pv = pool_key[order], pool_val[order]
    uk, start, cnt = np.unique(pk, return_index=True, return_counts=True)
    pos = {k: i for i, k in enumerate(uk)}
    keep = np.array([k in pos for k in ev_key])
    exp = np.full(len(ev_key), np.nan)
    sums = np.zeros(reps)
    n = int(keep.sum())
    for k in np.unique(ev_key[keep]):
        i = pos[k]
        vals = pv[start[i]:start[i] + cnt[i]]
        m = ev_key == k
        exp[m] = vals.mean()
        draws = rng.integers(0, len(vals), size=(reps, int(m.sum())))
        sums += vals[draws].sum(1)
    return {"exp": exp, "rep_means": sums / max(n, 1), "keep": keep}


def perm_p(obs: float, rep_means: np.ndarray) -> float:
    return float((1 + np.sum(rep_means >= obs)) / (len(rep_means) + 1))


def t_location(x: np.ndarray) -> dict:
    """Student-t MLE location / df / scale (house default for heavy-tailed returns); information only."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return {"n": int(len(x))}
    df, loc, sc = st.t.fit(x)
    return {"n": int(len(x)), "loc": float(loc), "df": float(df), "scale": float(sc), "mean": float(x.mean())}
