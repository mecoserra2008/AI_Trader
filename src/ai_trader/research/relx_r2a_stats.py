"""RELX-R2a statistics: robust ACF / VR, random-effects pooling, streaming two-way clustered OLS, HAC, DM-HLN, Holm / BY,
clustered quantile regression, stationary bootstrap, Onatski, Tucker congruence, Jonckheere-Terpstra, scalar Kalman betas.
Pure numpy / scipy; everything here is unit-tested in tests/test_relx_r2a.py."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

# ------------------------------------------------------------------ serial dependence


def lns_acf(x: np.ndarray, lags: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lobato-Nankervis-Savin robust ACF: rho_k, t_k = sum x_t x_t-k / sqrt(sum x_t^2 x_t-k^2) on demeaned x (pairs with both
    finite), and n_k. Heteroskedasticity-robust under uncorrelated (not independent) innovations."""
    x = np.asarray(x, float)
    m = np.nanmean(x)
    x = x - m
    rho, t, n = np.full(lags, np.nan), np.full(lags, np.nan), np.zeros(lags, int)
    fin = np.isfinite(x)
    den = np.nansum(x[fin] ** 2)
    for k in range(1, lags + 1):
        a, b = x[k:], x[:-k]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 30:
            continue
        p = a[ok] * b[ok]
        rho[k - 1] = p.sum() / den
        t[k - 1] = p.sum() / math.sqrt(max((p * p).sum(), 1e-300))
        n[k - 1] = ok.sum()
    return rho, t, n


def pacf_dl(rho: np.ndarray) -> np.ndarray:
    """Durbin-Levinson PACF from autocorrelations rho_1..rho_K."""
    K = len(rho)
    out = np.full(K, np.nan)
    if not np.all(np.isfinite(rho)):
        return out
    phi = np.zeros((K + 1, K + 1))
    phi[1, 1] = rho[0]
    out[0] = rho[0]
    for k in range(2, K + 1):
        num = rho[k - 1] - np.dot(phi[k - 1, 1:k], rho[k - 2::-1][:k - 1])
        den = 1 - np.dot(phi[k - 1, 1:k], rho[:k - 1])
        phi[k, k] = num / den if den != 0 else np.nan
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out[k - 1] = phi[k, k]
    return out


def vr_lomac(x: np.ndarray, q: int) -> tuple[float, float]:
    """Lo-MacKinlay variance ratio VR(q) with the heteroskedasticity-robust z* (overlapping q-sums), NaNs dropped."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4 * q:
        return np.nan, np.nan
    mu = x.mean()
    e = x - mu
    s1 = (e ** 2).sum() / (n - 1)
    cs = np.r_[0.0, np.cumsum(x)]
    sq = cs[q:] - cs[:-q] - q * mu
    m = q * (n - q + 1) * (1 - q / n)
    sq2 = (sq ** 2).sum() / m
    vr = sq2 / s1
    e2 = e ** 2
    den = (e2.sum()) ** 2
    theta = 0.0
    for j in range(1, q):
        dj = (e2[j:] * e2[:-j]).sum() / den * n
        theta += (2 * (q - j) / q) ** 2 * dj / n
    z = (vr - 1) / math.sqrt(theta) if theta > 0 else np.nan
    return float(vr), float(z)


# ------------------------------------------------------------------ pooling and multiple testing


def re_meta(est: np.ndarray, se: np.ndarray) -> dict:
    """DerSimonian-Laird random-effects pooled mean."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    k = len(est)
    if k == 0:
        return {"mu": np.nan, "se": np.nan, "z": np.nan, "tau2": np.nan, "k": 0, "i2": np.nan}
    w = 1 / se ** 2
    mu_f = (w * est).sum() / w.sum()
    Q = (w * (est - mu_f) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * est).sum() / ws.sum()
    s = math.sqrt(1 / ws.sum())
    i2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return {"mu": float(mu), "se": float(s), "z": float(mu / s), "tau2": float(tau2), "k": int(k), "i2": float(i2)}


def re_z_batch(est: np.ndarray, se: np.ndarray) -> np.ndarray:
    """RE z for many replications: est is (B, k), se (k,)."""
    w = 1 / se ** 2
    mu_f = est @ w / w.sum()
    Q = ((est - mu_f[:, None]) ** 2 * w).sum(1)
    k = est.shape[1]
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = np.maximum(0.0, (Q - (k - 1)) / c) if k > 1 else np.zeros(len(Q))
    ws = 1 / (se[None, :] ** 2 + tau2[:, None])
    mu = (ws * est).sum(1) / ws.sum(1)
    return mu * np.sqrt(ws.sum(1))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def holm_m(p, m: int) -> np.ndarray:
    """Holm adjustment with a declared family size m >= len(p) (unlisted members treated as p = 1)."""
    p = np.asarray(p, float)
    full = np.r_[p, np.ones(max(0, m - len(p)))]
    return holm(full)[: len(p)]


def by_adjust(p) -> np.ndarray:
    """Benjamini-Yekutieli adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    c = np.sum(1.0 / np.arange(1, m + 1))
    o = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for i, j in enumerate(o):
        rank = m - i
        run = min(run, p[j] * m * c / rank)
        adj[j] = min(1.0, run)
    return adj


def p_one(z: float, sign: int) -> float:
    """One-sided normal p for H1: sign * effect > 0."""
    if not np.isfinite(z):
        return np.nan
    return float(stats.norm.sf(sign * z))


def p_two(z: float) -> float:
    return float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan


# ------------------------------------------------------------------ regression


class PanelOLS2W:
    """Streaming pooled OLS with two-way (unit, time) clustered covariance (Cameron-Gelbach-Miller):
    pass 1 add(X, y) accumulates X'X, X'y; pass 2 add2(X, y, unit, time) accumulates cluster score sums.
    time must be an integer index in [0, T)."""

    def __init__(self, k: int, T: int) -> None:
        self.k, self.T = k, T
        self.xx = np.zeros((k, k))
        self.xy = np.zeros(k)
        self.n = 0
        self.beta = None
        self.st = np.zeros((T, k))
        self.unit_meat = np.zeros((k, k))
        self.het = np.zeros((k, k))
        self.units = 0

    def add(self, X: np.ndarray, y: np.ndarray) -> None:
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        X, y = X[ok], y[ok]
        self.xx += X.T @ X
        self.xy += X.T @ y
        self.n += len(y)

    def solve(self) -> np.ndarray:
        self.beta = np.linalg.solve(self.xx, self.xy)
        return self.beta

    def add2(self, X: np.ndarray, y: np.ndarray, time: np.ndarray, unit_ids: np.ndarray | None = None) -> None:
        """Second pass for one or more units. unit_ids: per-row unit label (None = the whole call is one unit)."""
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        X, y, time = X[ok], y[ok], time[ok]
        if len(y) == 0:
            return
        e = y - X @ self.beta
        s = X * e[:, None]
        np.add.at(self.st, time, s)
        self.het += s.T @ s
        if unit_ids is None:
            g = s.sum(0)
            self.unit_meat += np.outer(g, g)
            self.units += 1
        else:
            u = unit_ids[ok]
            uq, inv = np.unique(u, return_inverse=True)
            G = np.zeros((len(uq), self.k))
            np.add.at(G, inv, s)
            self.unit_meat += G.T @ G
            self.units += len(uq)

    def result(self) -> dict:
        bread = np.linalg.inv(self.xx)
        meat_t = self.st.T @ self.st
        V = bread @ (self.unit_meat + meat_t - self.het) @ bread
        d = np.diag(V)
        if (d <= 0).any():                                 # CGM can be non-PSD: fall back to the larger one-way
            V1, V2 = bread @ self.unit_meat @ bread, bread @ meat_t @ bread
            V = np.where(np.diag(V1)[:, None] >= np.diag(V2)[:, None], V1, V2)
        se = np.sqrt(np.maximum(np.diag(V), 1e-300))
        return {"beta": self.beta, "se": se, "t": self.beta / se, "n": self.n, "units": self.units,
                "times": int((np.abs(self.st).sum(1) > 0).sum()), "V": V}


def ols_nw(y: np.ndarray, X: np.ndarray, lag: int) -> dict:
    """OLS with Newey-West (Bartlett) HAC covariance; rows with NaN dropped (time order kept)."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    xx = np.linalg.inv(X.T @ X)
    b = xx @ X.T @ y
    e = y - X @ b
    s = X * e[:, None]
    S = s.T @ s
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        G = s[L:].T @ s[:-L]
        S += w * (G + G.T)
    V = xx @ S @ xx
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    r2 = 1 - (e @ e) / (((y - y.mean()) ** 2).sum()) if n > 1 else np.nan
    return {"beta": b, "se": se, "t": b / se, "n": n, "r2": float(r2), "V": V}


def ols_cluster(y: np.ndarray, X: np.ndarray, g: np.ndarray, g2: np.ndarray | None = None) -> dict:
    """OLS with one- or two-way clustered covariance (in memory)."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, g = y[ok], X[ok], g[ok]
    xx = np.linalg.inv(X.T @ X)
    b = xx @ X.T @ y
    e = y - X @ b
    s = X * e[:, None]

    def meat(lbl):
        _, inv = np.unique(lbl, return_inverse=True)
        G = np.zeros((inv.max() + 1, X.shape[1]))
        np.add.at(G, inv, s)
        return G.T @ G

    M = meat(g)
    if g2 is not None:
        g2 = g2[ok]
        M = M + meat(g2) - s.T @ s                       # (g, g2) cells are single observations
    V = xx @ M @ xx
    d = np.diag(V)
    if (d <= 0).any():
        V = xx @ meat(g) @ xx
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    return {"beta": b, "se": se, "t": b / se, "n": len(y), "V": V}


def dm_hln(d: np.ndarray, h: int = 1) -> dict:
    """Diebold-Mariano on a loss differential series d (comparator loss - model loss; > 0 means the model is better), NW lag
    h - 1 (at least 1), Harvey-Leybourne-Newbold small-sample correction; one-sided p for mean(d) > 0 from t(n-1)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"mean": np.nan, "t": np.nan, "p": np.nan, "n": n}
    m = d.mean()
    e = d - m
    lag = max(1, h - 1)
    g0 = (e @ e) / n
    lrv = g0
    for L in range(1, lag + 1):
        lrv += 2 * (1 - L / (lag + 1)) * (e[L:] @ e[:-L]) / n
    if lrv <= 0:
        lrv = g0
    t = m / math.sqrt(lrv / n)
    corr = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    t *= corr
    return {"mean": float(m), "t": float(t), "p": float(stats.t.sf(t, n - 1)), "n": n}


# ------------------------------------------------------------------ quantile regression


def qr_fit(y: np.ndarray, X: np.ndarray, tau: float, max_iter: int = 200) -> np.ndarray:
    """Linear quantile regression by iteratively reweighted least squares on the check loss (statsmodels-style)."""
    from statsmodels.regression.quantile_regression import QuantReg

    return QuantReg(y, X).fit(q=tau, max_iter=max_iter, p_tol=1e-6).params


def qr_cluster_cov(y: np.ndarray, X: np.ndarray, betas: dict, cl: np.ndarray) -> np.ndarray:
    """Joint cluster-robust covariance of QR slopes across taus (Parente-Santos Silva sandwich, Powell kernel).
    betas: {tau: beta}. Returns a (len(taus) k) x (len(taus) k) matrix in the order of sorted taus."""
    taus = sorted(betas)
    n, k = X.shape
    _, inv = np.unique(cl, return_inverse=True)
    G = inv.max() + 1
    H, S = [], []
    for tau in taus:
        u = y - X @ betas[tau]
        hn = 1.06 * min(np.std(u), stats.iqr(u) / 1.34) * n ** (-1 / 5)
        hn = max(hn, 1e-8)
        f = (np.abs(u) <= hn) / (2 * hn)
        H.append((X * f[:, None]).T @ X / n)
        psi = tau - (u < 0)
        sc = np.zeros((G, k))
        np.add.at(sc, inv, X * psi[:, None])
        S.append(sc)
    m = len(taus)
    V = np.zeros((m * k, m * k))
    Hi = [np.linalg.pinv(h) for h in H]
    for a in range(m):
        for b in range(m):
            M = S[a].T @ S[b] / n
            V[a * k:(a + 1) * k, b * k:(b + 1) * k] = Hi[a] @ M @ Hi[b] / n
    return V


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    u = y - q
    return np.maximum(tau * u, (tau - 1) * u)


# ------------------------------------------------------------------ bootstrap and misc


def stationary_boot_idx(T: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (circular)."""
    p = 1.0 / mean_block
    starts = rng.random(T) < p
    starts[0] = True
    idx = np.empty(T, dtype=np.int64)
    new = rng.integers(0, T, size=T)
    cur = 0
    for t in range(T):
        cur = new[t] if starts[t] else (cur + 1) % T
        idx[t] = cur
    return idx


def stationary_boot_idx_fast(T: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Vectorised stationary bootstrap indices."""
    p = 1.0 / mean_block
    starts = rng.random(T) < p
    starts[0] = True
    sid = np.cumsum(starts) - 1
    st_pos = np.flatnonzero(starts)
    base = rng.integers(0, T, size=len(st_pos))
    off = np.arange(T) - st_pos[sid]
    return (base[sid] + off) % T


def block_boot_ids(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cluster bootstrap: resample unique group labels with replacement, return the row indices (concatenated)."""
    uq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(uq)))]
    pick = rng.integers(0, len(uq), size=len(uq))
    return np.concatenate([order[bounds[g]:bounds[g + 1]] for g in pick])


def onatski(eig: np.ndarray, rmax: int = 8, iters: int = 10) -> int:
    """Onatski (2010) edge-distribution estimator of the number of factors from descending eigenvalues."""
    lam = np.sort(np.asarray(eig, float))[::-1]
    j = rmax + 1
    r = 0
    for _ in range(iters):
        if j + 4 >= len(lam):
            break
        yv = lam[j - 1:j + 4]
        xv = np.arange(j - 1, j + 4) ** (2 / 3)
        beta = np.polyfit(xv, yv, 1)[0]
        delta = 2 * abs(beta)
        diffs = lam[:rmax] - lam[1:rmax + 1]
        above = np.flatnonzero(diffs >= delta)
        r_new = int(above.max() + 1) if len(above) else 0
        if r_new == r and _ > 0:
            break
        r = r_new
        j = r + 1
    return r


def mp_edge(n: int, p: int, var: float = 1.0) -> float:
    q = p / n
    return var * (1 + math.sqrt(q)) ** 2


def tucker(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = math.sqrt((a @ a) * (b @ b))
    return float(abs(a @ b) / den) if den > 0 else np.nan


def jonckheere(groups: list[np.ndarray]) -> tuple[float, float]:
    """Jonckheere-Terpstra statistic z and one-sided p for an increasing trend across ordered groups (normal approx, ties
    counted 1/2)."""
    J = 0.0
    ns = [len(g) for g in groups]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a = np.asarray(groups[i])[:, None]
            b = np.asarray(groups[j])[None, :]
            J += (b > a).sum() + 0.5 * (b == a).sum()
    N = sum(ns)
    mu = (N ** 2 - sum(n ** 2 for n in ns)) / 4
    var = (N ** 2 * (2 * N + 3) - sum(n ** 2 * (2 * n + 3) for n in ns)) / 72
    z = (J - mu) / math.sqrt(var) if var > 0 else np.nan
    return float(z), float(stats.norm.sf(z))


def cross_quantilogram(a: np.ndarray, b: np.ndarray, qa: float, qb: float, tau: float, k: int) -> float:
    """rho_tau(k) between a_t and b_t-k from quantile hits psi = tau - 1{x < q}."""
    pa = tau - (a < qa).astype(float)
    pb = tau - (b < qb).astype(float)
    x, y = pa[k:], pb[:-k]
    ok = np.isfinite(a[k:]) & np.isfinite(b[:-k])
    x, y = x[ok], y[ok]
    den = math.sqrt((x @ x) * (y @ y))
    return float(x @ y / den) if den > 0 else np.nan


# ------------------------------------------------------------------ scalar Kalman for time-varying betas


def kalman_beta_grid(y: np.ndarray, x: np.ndarray, qs: np.ndarray, rs: np.ndarray, nu: float | None = None,
                     b0: float = 1.0, p0: float = 1.0, alpha: float = 0.0) -> dict:
    """Random-walk beta y_t = alpha + beta_t x_t + e_t, e ~ N(0, R) (or t(nu) via a robust weighted update), beta_t =
    beta_t-1 + w_t, w ~ N(0, Q). Vectorised over a grid of (Q, R) pairs; returns the log likelihood per pair and, for the
    best pair, the one-step predictions (beta_t|t-1, F_t). NaN observations skip the update."""
    Q, R = np.asarray(qs, float), np.asarray(rs, float)
    G = len(Q)
    b = np.full(G, b0)
    P = np.full(G, p0)
    ll = np.zeros(G)
    n = len(y)
    pred_b = np.full((n, G), np.nan, dtype=np.float32) if G <= 4 else None
    pred_F = np.full((n, G), np.nan, dtype=np.float32) if G <= 4 else None
    for t in range(n):
        P = P + Q
        xt, yt = x[t], y[t]
        if pred_b is not None:
            pred_b[t] = b
        if not (np.isfinite(xt) and np.isfinite(yt)):
            continue
        F = xt * xt * P + R
        if pred_F is not None:
            pred_F[t] = F
        v = yt - alpha - b * xt
        if nu is None:
            ll += -0.5 * (np.log(2 * np.pi * F) + v * v / F)
            w = 1.0
        else:
            s2 = F * (nu - 2) / nu
            ll += (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * np.log(np.pi * nu * s2)
                   - (nu + 1) / 2 * np.log1p(v * v / (nu * s2)))
            w = (nu + 1) / (nu + v * v / s2)
        K = P * xt / F
        b = b + w * K * v
        P = P - w * K * xt * P
        P = np.maximum(P, 1e-12)
    return {"ll": ll, "pred_b": pred_b, "pred_F": pred_F}
