"""ACFR statistics: within-regime ACF with heteroskedasticity-robust inference (Taylor / Lo-MacKinlay, Driscoll-Kraay on
daily-aggregated influence functions, stationary bootstrap), Wald equality across regime values, PACF by OLS with White
SEs, structure-function H, GPH / local Whittle d, a fractional-OU rough-vol simulator. Pure functions (tests in
tests/test_acfr.py)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

DAY = 86_400_000


def nw_auto(n: int) -> int:
    return int(math.floor(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def nw_cov(Psi: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West (Bartlett) long-run covariance of the SUM of the rows of Psi (T x p, zero-mean influence terms):
    Var(sum_t psi_t) ~ sum_t psi psi' + sum_l w_l (Gamma_l + Gamma_l')."""
    P = np.asarray(Psi, float)
    if P.ndim == 1:
        P = P[:, None]
    P = np.where(np.isfinite(P), P, 0.0)
    S = P.T @ P
    T = P.shape[0]
    for l in range(1, min(lag, T - 1) + 1):
        G = P[l:].T @ P[:-l]
        S += (1 - l / (lag + 1)) * (G + G.T)
    return S


def rho_from_daily(A: np.ndarray, B: np.ndarray) -> float:
    b = B.sum()
    return float(A.sum() / b) if b > 0 else float("nan")


def dk_se(A: np.ndarray, B: np.ndarray, lag: int) -> tuple[float, float]:
    """rho = sum A / sum B and its Driscoll-Kraay SE from daily sums A_d, B_d (influence (A_d - rho B_d) / sum B)."""
    b = B.sum()
    if b <= 0:
        return float("nan"), float("nan")
    rho = A.sum() / b
    psi = (A - rho * B) / b
    return float(rho), float(math.sqrt(max(nw_cov(psi[:, None], lag)[0, 0], 0.0)))


def taylor_se(T2: np.ndarray, B: np.ndarray) -> float:
    """Taylor (1984) / Lo-MacKinlay heteroskedasticity-robust SE of the lag-k autocorrelation under an MDS null."""
    b = B.sum()
    return float(math.sqrt(T2.sum()) / b) if b > 0 else float("nan")


def wald_equal(rhos: np.ndarray, Psi: np.ndarray, lag: int) -> dict:
    """Wald test of rho_1 = ... = rho_G from the stacked influence matrix Psi (days x G). Returns chi2, df, p."""
    G = len(rhos)
    if G < 2:
        return {"chi2": float("nan"), "df": 0, "p": float("nan")}
    V = nw_cov(Psi, lag)
    R = np.zeros((G - 1, G))
    R[:, 0] = 1.0
    R[np.arange(G - 1), np.arange(1, G)] = -1.0
    d = R @ rhos
    M = R @ V @ R.T
    try:
        chi = float(d @ np.linalg.solve(M, d))
    except np.linalg.LinAlgError:
        chi = float(d @ np.linalg.pinv(M) @ d)
    return {"chi2": chi, "df": G - 1, "p": float(stats.chi2.sf(chi, G - 1))}


def contrast(rho_a: float, rho_b: float, psi_a: np.ndarray, psi_b: np.ndarray, lag: int) -> dict:
    d = rho_a - rho_b
    v = nw_cov((psi_a - psi_b)[:, None], lag)[0, 0]
    se = math.sqrt(max(v, 1e-300))
    z = d / se
    return {"diff": float(d), "se": float(se), "z": float(z), "p_two": float(2 * stats.norm.sf(abs(z))),
            "p_gt0": float(stats.norm.sf(z)), "p_lt0": float(stats.norm.cdf(z))}


def stationary_boot_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap index (circular), geometric block lengths with the given mean."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        s = rng.integers(n)
        L = int(rng.geometric(p))
        take = min(L, n - i)
        idx[i:i + take] = (s + np.arange(take)) % n
        i += take
    return idx


def boot_rho_diff(Aa, Ba, Ab, Bb, mean_block: float, B: int = 499, seed: int = 0) -> dict:
    """Stationary bootstrap (resampling days jointly) of rho_a - rho_b from daily sums; two-sided p by percentile
    centring (share of |d* - d| >= |d|)."""
    rng = np.random.default_rng(seed)
    n = len(Aa)
    d0 = Aa.sum() / Ba.sum() - Ab.sum() / Bb.sum()
    ds = np.empty(B)
    for b in range(B):
        ix = stationary_boot_idx(n, mean_block, rng)
        ds[b] = Aa[ix].sum() / max(Ba[ix].sum(), 1e-300) - Ab[ix].sum() / max(Bb[ix].sum(), 1e-300)
    return {"diff": float(d0), "lo": float(np.percentile(ds, 2.5)), "hi": float(np.percentile(ds, 97.5)),
            "p_two": float(np.mean(np.abs(ds - d0) >= abs(d0))), "sd": float(ds.std(ddof=1))}


# ------------------------------------------------------------------ PACF by OLS (rows whose bars t..t-K are all in g)


def lag_design(x: np.ndarray, K: int) -> np.ndarray:
    T = len(x)
    M = np.full((T, K + 1), np.nan)
    for j in range(K + 1):
        M[j:, j] = x[: T - j]
    return M                                                # column 0 = x_t, column j = x_{t-j}


def pacf_ols(x: np.ndarray, rowmask: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray, int]:
    """PACF(k) = last coefficient of an AR(k) OLS with intercept, k = 1..K, on the common row set; White SEs."""
    M = lag_design(x, K)
    ok = rowmask & np.isfinite(M).all(1)
    M = M[ok]
    n = len(M)
    pac, se = np.full(K, np.nan), np.full(K, np.nan)
    if n < 50 * (K + 1):
        return pac, se, n
    y = M[:, 0]
    for k in range(1, K + 1):
        X = np.column_stack([np.ones(n), M[:, 1:k + 1]])
        XtX = X.T @ X
        b = np.linalg.solve(XtX, X.T @ y)
        e = y - X @ b
        Xe = X * e[:, None]
        Ai = np.linalg.inv(XtX)
        V = Ai @ (Xe.T @ Xe) @ Ai
        pac[k - 1] = b[-1]
        se[k - 1] = math.sqrt(max(V[-1, -1], 0.0))
    return pac, se, n


def durbin_levinson(rho: np.ndarray) -> np.ndarray:
    """PACF from autocorrelations rho_1..rho_K."""
    K = len(rho)
    phi = np.zeros((K + 1, K + 1))
    pac = np.zeros(K)
    phi[1, 1] = pac[0] = rho[0]
    for k in range(2, K + 1):
        num = rho[k - 1] - np.sum(phi[k - 1, 1:k] * rho[k - 2::-1][: k - 1])
        den = 1 - np.sum(phi[k - 1, 1:k] * rho[: k - 1])
        phi[k, k] = num / den if den != 0 else np.nan
        phi[k, 1:k] = phi[k - 1, 1:k] - phi[k, k] * phi[k - 1, k - 1:0:-1]
        pac[k - 1] = phi[k, k]
    return pac


# ------------------------------------------------------------------ roughness / long memory


def struct_m(x: np.ndarray, Ds: np.ndarray, q: float, origin_mask: np.ndarray | None = None,
             end_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """sum and count of |x[t+D] - x[t]|^q over origins t (optionally restricted by origin_mask / both-endpoint mask)."""
    T = len(x)
    S, N = np.zeros(len(Ds)), np.zeros(len(Ds))
    for i, D in enumerate(Ds):
        a, b = x[: T - D], x[D:]
        ok = np.isfinite(a) & np.isfinite(b)
        if origin_mask is not None:
            ok &= origin_mask[: T - D]
        if end_mask is not None:
            ok &= end_mask[D:]
        S[i] = np.sum(np.abs(b[ok] - a[ok]) ** q)
        N[i] = ok.sum()
    return S, N


def slope_H(m: np.ndarray, Ds: np.ndarray, q: float = 2.0) -> float:
    ok = np.isfinite(m) & (m > 0)
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(Ds[ok]), np.log(m[ok]), 1)[0] / q)


def periodogram(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x)
    I = (np.abs(f) ** 2) / (2 * math.pi * n)
    lam = 2 * math.pi * np.arange(len(f)) / n
    return lam[1:], I[1:]


def gph_d(x: np.ndarray, power: float = 0.5) -> float:
    """Geweke-Porter-Hudak log-periodogram d with m = n^power frequencies."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 64:
        return float("nan")
    lam, I = periodogram(x)
    m = max(int(n ** power), 8)
    lam, I = lam[:m], I[:m]
    ok = I > 0
    reg = -2 * np.log(2 * np.sin(lam[ok] / 2))
    return float(np.polyfit(reg, np.log(I[ok]), 1)[0])


def local_whittle_d(x: np.ndarray, power: float = 0.65) -> float:
    """Robinson (1995) local Whittle d with m = n^power, minimised on [-0.49, 1.49] (bounded scalar search)."""
    from scipy.optimize import minimize_scalar

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 64:
        return float("nan")
    lam, I = periodogram(x)
    m = max(int(n ** power), 8)
    lam, I = lam[:m], I[:m]
    ll = np.log(lam)

    def R(d):
        g = np.mean(lam ** (2 * d) * I)
        return math.log(max(g, 1e-300)) - 2 * d * ll.mean()

    r = minimize_scalar(R, bounds=(-0.49, 1.49), method="bounded")
    return float(r.x)


def fgn(n: int, H: float, rng: np.random.Generator) -> np.ndarray:
    """Fractional Gaussian noise (unit variance) by Davies-Harte circulant embedding."""
    k = np.arange(n + 1)
    g = 0.5 * ((k + 1.0) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1.0) ** (2 * H))
    c = np.r_[g, g[-2:0:-1]]
    lam = np.fft.fft(c).real
    lam = np.maximum(lam, 0.0)
    M = len(c)
    W = rng.standard_normal(M) + 1j * rng.standard_normal(M)
    Z = np.fft.fft(np.sqrt(lam / M) * W)
    return Z.real[:n]


def fou_logvol(n: int, H: float, nu: float, lam: float, m: float, rng: np.random.Generator, burn: int = 2000) -> np.ndarray:
    """X_{t+1} = X_t - lam (X_t - m) + nu * fGn_t (Euler, unit step): a rough fractional OU log-vol path."""
    e = fgn(n + burn, H, rng) * nu
    X = np.empty(n + burn)
    X[0] = m
    a = 1 - lam
    for t in range(1, n + burn):
        X[t] = m + a * (X[t - 1] - m) + e[t]
    return X[burn:]
