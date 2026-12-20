"""TRB core: pure functions for the multi-pair trend book study (block TRB, registered 87ab719).

Pairwise-complete correlations on masked panels (bootstrap via row counts), effective number of bets, the stationary
bootstrap (Politis & Romano 1994), portfolio constructions (inverse vol, equal risk contribution, HRP), NW regressions and
Sharpe-difference bootstraps. No I/O here; tests in tests/test_trb.py.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

SEED = 20261220


# ------------------------------------------------------------------ correlations / ENB


def masked_corr(X: np.ndarray, M: np.ndarray, c: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete Pearson correlation of the columns of X over rows where both columns are valid (M), each row
    weighted by the count c (bootstrap multiplicities; default 1). Returns (corr, n_common); corr NaN where undefined."""
    Mf = M.astype(float)
    if c is not None:
        Mw = Mf * c[:, None]
    else:
        Mw = Mf
    Xm = np.where(M, X, 0.0)
    n = Mw.T @ Mf                                   # n[i, j] = sum_t c_t M_it M_jt
    Sx = (Xm * c[:, None] if c is not None else Xm).T @ Mf          # Sx[i, j] = sum_t c_t x_it M_it M_jt
    Sxx = ((Xm * Xm) * c[:, None] if c is not None else Xm * Xm).T @ Mf
    Sxy = (Xm * c[:, None] if c is not None else Xm).T @ Xm
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = n * Sxy - Sx * Sx.T
        vi = n * Sxx - Sx * Sx
        vj = vi.T
        r = cov / np.sqrt(vi * vj)
    r[~np.isfinite(r)] = np.nan
    np.fill_diagonal(r, 1.0)
    return r, n


def upper(a: np.ndarray, k: int = 1) -> np.ndarray:
    return a[np.triu_indices(a.shape[0], k)]


def enb(C: np.ndarray) -> float:
    """Effective number of bets: exp of the entropy of the normalised eigenvalues of a correlation matrix."""
    lam = np.clip(np.linalg.eigvalsh((C + C.T) / 2), 0.0, None)
    p = lam / lam.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def stat_boot_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap indices (circular), geometric block lengths with mean `mean_block`."""
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        start = rng.integers(0, n)
        L = int(rng.geometric(1.0 / mean_block))
        L = min(L, n - i)
        out[i:i + L] = (start + np.arange(L)) % n
        i += L
    return out


def counts(idx: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(idx, minlength=n).astype(float)


# ------------------------------------------------------------------ constructions


def shrink_psd(R: np.ndarray, delta: float = 0.5, floor: float = 1e-4) -> np.ndarray:
    """R_s = (1 - delta) R + delta I with NaN -> 0 off-diagonal, eigenvalues clipped at `floor`, unit diagonal."""
    R = np.where(np.isfinite(R), R, 0.0)
    np.fill_diagonal(R, 1.0)
    Rs = (1 - delta) * R + delta * np.eye(len(R))
    lam, V = np.linalg.eigh((Rs + Rs.T) / 2)
    Rs = (V * np.clip(lam, floor, None)) @ V.T
    d = np.sqrt(np.diag(Rs))
    return Rs / np.outer(d, d)


def w_iv(sig: np.ndarray) -> np.ndarray:
    w = 1.0 / sig
    return w / w.sum()


def w_erc(S: np.ndarray, tol: float = 1e-10, it: int = 2000) -> np.ndarray:
    """Long-only equal-risk-contribution weights (cyclical coordinate descent, Griveau-Billion et al. 2013), sum 1."""
    n = len(S)
    x = 1.0 / np.sqrt(np.diag(S))
    x = x / x.sum()
    b = 1.0 / n
    for _ in range(it):
        x_old = x.copy()
        for i in range(n):
            a = S[i, i]
            bb = S[i] @ x - a * x[i]
            x[i] = (-bb + np.sqrt(bb * bb + 4 * a * b)) / (2 * a)
        if np.max(np.abs(x - x_old)) < tol * max(1.0, np.max(np.abs(x))):
            break
    return x / x.sum()


def risk_contrib(w: np.ndarray, S: np.ndarray) -> np.ndarray:
    m = S @ w
    return w * m / (w @ m)


def w_hrp(S: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity (Lopez de Prado 2016): single linkage on d = sqrt((1 - rho) / 2), quasi-diagonal order,
    recursive bisection with inverse-variance cluster weights."""
    n = len(S)
    if n == 1:
        return np.ones(1)
    sd = np.sqrt(np.diag(S))
    R = S / np.outer(sd, sd)
    D = np.sqrt(np.clip((1 - R) / 2, 0.0, None))
    np.fill_diagonal(D, 0.0)
    order = leaves_list(linkage(squareform(D, checks=False), method="single"))
    w = np.ones(n)
    clusters = [list(order)]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) <= 1:
                continue
            h = len(c) // 2
            c1, c2 = c[:h], c[h:]

            def cvar(ix):
                sub = S[np.ix_(ix, ix)]
                iv = 1.0 / np.diag(sub)
                iv = iv / iv.sum()
                return float(iv @ sub @ iv)
            v1, v2 = cvar(c1), cvar(c2)
            a = 1 - v1 / (v1 + v2)
            w[c1] *= a
            w[c2] *= 1 - a
            nxt += [c1, c2]
        clusters = nxt
    return w / w.sum()


# ------------------------------------------------------------------ inference


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def ols_nw(y: np.ndarray, X: np.ndarray, lag: int) -> dict:
    """OLS of y on [1, X] with Newey-West (Bartlett, `lag`) standard errors. Returns coefficients, se, t, one-sided p."""
    y = np.asarray(y, float)
    Xc = np.column_stack([np.ones(len(y)), X]) if X is not None and np.size(X) else np.ones((len(y), 1))
    XtX_inv = np.linalg.pinv(Xc.T @ Xc)
    b = XtX_inv @ Xc.T @ y
    e = y - Xc @ b
    u = Xc * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = np.where(se > 0, b / np.where(se > 0, se, 1), 0.0)
    dfree = max(len(y) - Xc.shape[1], 1)
    r2 = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum()) if len(y) > 1 and np.var(y) > 0 else float("nan")
    return {"b": b.tolist(), "se": se.tolist(), "t": t.tolist(), "p_gt": [float(stats.t.sf(v, dfree)) for v in t],
            "p_lt": [float(stats.t.cdf(v, dfree)) for v in t], "n": int(len(y)), "r2": r2, "resid_sd": float(e.std(ddof=Xc.shape[1]))}


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, mean_block: float, reps: int = 2000, seed: int = SEED) -> dict:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) (per period). p_gt = share of reps <= 0; p_lt = share >= 0."""
    rng = np.random.default_rng(seed)
    n = len(a)
    obs = sharpe(a) - sharpe(b)
    ds = np.empty(reps)
    for i in range(reps):
        ix = stat_boot_idx(n, mean_block, rng)
        ds[i] = sharpe(a[ix]) - sharpe(b[ix])
    return {"diff": obs, "p_gt": float(np.mean(ds <= 0)), "p_lt": float(np.mean(ds >= 0)),
            "ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))], "reps": reps}


def boot_corr_ci(X: np.ndarray, mean_block: float, reps: int = 1000, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correlation matrix of the columns of X (complete rows) with stationary-bootstrap 90 % CIs."""
    rng = np.random.default_rng(seed)
    C = np.corrcoef(X, rowvar=False)
    bs = np.empty((reps, *C.shape))
    for i in range(reps):
        ix = stat_boot_idx(len(X), mean_block, rng)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs[i] = np.corrcoef(X[ix], rowvar=False)
    return C, np.nanquantile(bs, 0.05, axis=0), np.nanquantile(bs, 0.95, axis=0)
