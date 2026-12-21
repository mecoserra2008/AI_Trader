"""RVX core: pure functions for the realised-volatility forecasting study (block RVX, registered 10e631d).

Hourly window sums (VOLTF Grid.back rule on hourly RV), the M0..M4 designs, Gram-matrix walk-forward fits (OLS and
standardised ridge with a time-ordered validation split), QLIKE, and the coverage tests of H-RVX-3 (Kupiec,
Christoffersen, day-bootstrap coverage-error test). No I/O here; tests in tests/test_rvx.py.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

HOUR = 3_600_000
DAY = 86_400_000
EPS = 1e-14
HORIZONS = (1, 4, 24)
HAR_W = {1: (1, 4, 24, 168), 4: (4, 24, 168), 24: (24, 168, 720)}
NLAG = 48
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
MIN_HIST_DAYS = 60
MODELS = ("M0", "M1", "M2", "M3", "M4")
EXTRA = ("M0p", "M1p")
SEED = 20261221


# ------------------------------------------------------------------ hourly window sums


def back_sum(a: np.ndarray, w: int, min_cov: float = 0.8) -> np.ndarray:
    """Sum of a[i-w+1 .. i] rescaled to full coverage (w / count); NaN if the window starts before the array or fewer than
    min_cov * w values are finite (VOLTF Grid.back on an hourly grid)."""
    fin = np.isfinite(a)
    c = np.r_[0.0, np.cumsum(np.where(fin, a, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    i = np.arange(len(a))
    lo = i + 1 - w
    out = np.full(len(a), np.nan)
    m = lo >= 0
    cov = cn[i[m] + 1] - cn[lo[m]]
    v = c[i[m] + 1] - c[lo[m]]
    out[m] = np.where(cov >= min_cov * w, v * (w / np.maximum(cov, 1)), np.nan)
    return out


def fwd_sum_all(a: np.ndarray, k: int) -> np.ndarray:
    """Sum of a[i+1 .. i+k], NaN unless all k values are finite."""
    fin = np.isfinite(a)
    c = np.r_[0.0, np.cumsum(np.where(fin, a, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    n = len(a)
    out = np.full(n, np.nan)
    i = np.arange(max(0, n - k))
    full = (cn[i + k + 1] - cn[i + 1]) == k
    out[: len(i)] = np.where(full, c[i + k + 1] - c[i + 1], np.nan)
    return out


def lag_matrix(x: np.ndarray, L: int = NLAG) -> np.ndarray:
    """M[i, j] = x[i - j], j = 0 .. L-1 (NaN before the start)."""
    n = len(x)
    M = np.full((n, L), np.nan)
    for j in range(L):
        M[j:, j] = x[: n - j]
    return M


def safe_log(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


# ------------------------------------------------------------------ designs


def har_block(rv: np.ndarray, h: int) -> np.ndarray:
    """VOLTF log-HAR terms: ln(back_sum(rv, w) * h / w + EPS) for the horizon's windows (row i = hour ending at the origin)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([np.log(back_sum(rv, w) * h / w + EPS) for w in HAR_W[h]])


def diurnal_block(origin_ms: np.ndarray, h: int) -> np.ndarray:
    """VOLTF diurnal harmonics of the origin's time of day (none at 24h)."""
    if h == 24:
        return np.empty((len(origin_ms), 0))
    tod = ((origin_ms // 60_000) % 1440) / 1440.0
    cols = []
    for k in (1, 2, 3):
        cols += [np.sin(2 * math.pi * k * tod), np.cos(2 * math.pi * k * tod)]
    return np.column_stack(cols)


def hod_dummies(origin_ms: np.ndarray) -> np.ndarray:
    """23 hour-of-day dummies of the origin (hour 0 = base)."""
    hod = (origin_ms // HOUR) % 24
    return (hod[:, None] == np.arange(1, 24)[None, :]).astype(float)


def designs(h: int, origin_ms: np.ndarray, rv_by: np.ndarray, rv_bn: np.ndarray, atfi: np.ndarray, vpin: np.ndarray,
            cal: np.ndarray) -> dict[str, np.ndarray]:
    """Regressor matrices (with intercept) of M0..M4 at hourly origins; cal = (Sat/Sun, TradFi weekend) at the origin."""
    one = np.ones((len(origin_ms), 1))
    di = diurnal_block(origin_ms, h)
    m0 = np.hstack([one, har_block(rv_by, h), di, cal])
    m1 = np.hstack([one, har_block(rv_bn, h), di, cal])
    lbn = lag_matrix(safe_log(rv_bn))
    hd = hod_dummies(origin_ms)
    m2 = np.hstack([one, lbn, hd])
    m3 = np.hstack([m2, lag_matrix(safe_log(rv_by))])
    m4 = np.hstack([m2, atfi[:, None], vpin[:, None]])
    return {"M0": m0, "M1": m1, "M2": m2, "M3": m3, "M4": m4}


# ------------------------------------------------------------------ Gram walk-forward


def month_index(ms: np.ndarray) -> np.ndarray:
    """Months since 1970-01 of epoch-ms timestamps."""
    return np.asarray(ms, dtype="int64").astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)


def month_start_ms(m: int) -> int:
    return int(np.datetime64(int(m), "M").astype("datetime64[ms]").astype(np.int64))


class Gram:
    """Per-bucket sufficient statistics (X'X, X'y, y'y) of a linear model; buckets = label-end months."""

    def __init__(self, k: int):
        self.k = k
        self.G: dict[int, np.ndarray] = {}
        self.c: dict[int, np.ndarray] = {}
        self.yy: dict[int, float] = {}

    def add(self, X: np.ndarray, y: np.ndarray, bucket: np.ndarray) -> None:
        for b in np.unique(bucket):
            m = bucket == b
            Xb, yb = X[m], y[m]
            b = int(b)
            if b not in self.G:
                self.G[b] = np.zeros((self.k, self.k))
                self.c[b] = np.zeros(self.k)
                self.yy[b] = 0.0
            self.G[b] += Xb.T @ Xb
            self.c[b] += Xb.T @ yb
            self.yy[b] += float(yb @ yb)

    def merge(self, other: Gram) -> None:
        for b in other.G:
            if b not in self.G:
                self.G[b], self.c[b], self.yy[b] = other.G[b].copy(), other.c[b].copy(), other.yy[b]
            else:
                self.G[b] += other.G[b]
                self.c[b] += other.c[b]
                self.yy[b] += other.yy[b]

    def total(self, buckets) -> tuple[np.ndarray, np.ndarray, float]:
        G, c, yy = np.zeros((self.k, self.k)), np.zeros(self.k), 0.0
        for b in buckets:
            if b in self.G:
                G += self.G[b]
                c += self.c[b]
                yy += self.yy[b]
        return G, c, yy


def ols_from_gram(G: np.ndarray, c: np.ndarray, yy: float) -> tuple[np.ndarray, float]:
    """OLS coefficients and residual variance (ddof = k) from the Gram statistics."""
    n, k = G[0, 0], len(c)
    b = np.linalg.lstsq(G, c, rcond=None)[0]
    sse = max(yy - 2 * b @ c + b @ G @ b, 0.0)
    return b, sse / max(n - k, 1)


def std_transform(G: np.ndarray) -> np.ndarray:
    """A with x_std = A x (x[0] = 1): x_std_k = (x_k - mu_k) / sd_k from the Gram's training moments."""
    n = G[0, 0]
    mu = G[0] / n
    var = np.diag(G) / n - mu ** 2
    sd = np.sqrt(np.where(var > 1e-12, var, 1.0))
    k = len(mu)
    A = np.eye(k)
    A[1:, 0] = -mu[1:] / sd[1:]
    A[1:, 1:] = np.diag(1.0 / sd[1:])
    return A


def ridge_from_gram(G: np.ndarray, c: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge on standardised slopes (intercept free), penalty alpha * n; returns raw-scale coefficients."""
    A = std_transform(G)
    Gs = A @ G @ A.T
    cs = A @ c
    P = np.eye(len(c)) * alpha * G[0, 0]
    P[0, 0] = 0.0
    bs = np.linalg.solve(Gs + P, cs)
    return A.T @ bs


def sse_of(G: np.ndarray, c: np.ndarray, yy: float, b: np.ndarray) -> float:
    return float(yy - 2 * b @ c + b @ G @ b)


def fit_at(gram: Gram, refit_month: int, ridge: bool, min_rows: int) -> dict | None:
    """Fit on the buckets (label-end months) strictly before refit_month. Ridge: alpha by SSE on the last ~20 % of the
    training rows (cut at a bucket boundary), then refit on all training rows."""
    bk = sorted(b for b in gram.G if b < refit_month)
    if not bk:
        return None
    G, c, yy = gram.total(bk)
    n = G[0, 0]
    if n < max(min_rows, 10 * gram.k):
        return None
    if not ridge:
        b, s2 = ols_from_gram(G, c, yy)
        return {"b": b, "s2": s2, "n": n, "alpha": None}
    ns = np.array([gram.G[x][0, 0] for x in bk])
    cum = np.cumsum(ns) / n
    j = int(np.searchsorted(cum, 0.8))                    # first bucket at which >= 80 % of the rows are covered
    cut = j + 1
    alpha = ALPHAS[len(ALPHAS) // 2]
    if 0 < cut < len(bk):
        Gf, cf, _ = gram.total(bk[:cut])
        Gv, cv, yv = gram.total(bk[cut:])
        if Gf[0, 0] >= 10 * gram.k:
            sse = {a: sse_of(Gv, cv, yv, ridge_from_gram(Gf, cf, a)) for a in ALPHAS}
            alpha = min(ALPHAS, key=lambda a: sse[a])
    b = ridge_from_gram(G, c, alpha)
    s2 = max(sse_of(G, c, yy, b), 0.0) / max(n - gram.k, 1)
    return {"b": b, "s2": s2, "n": n, "alpha": alpha}


def walk_forward(gram: Gram, months: np.ndarray, ridge: bool, min_rows: int = 0) -> dict[int, dict]:
    """Fits for every forecast month (origin month m uses buckets < m)."""
    return {int(m): f for m in np.unique(months) if (f := fit_at(gram, int(m), ridge, min_rows)) is not None}


def predict(X: np.ndarray, months: np.ndarray, fits: dict[int, dict]) -> tuple[np.ndarray, np.ndarray]:
    """(mean log RV, residual variance) per row from the fit of its origin month; NaN where no fit."""
    m = np.full(len(X), np.nan)
    s2 = np.full(len(X), np.nan)
    for mo in np.unique(months):
        f = fits.get(int(mo))
        if f is None:
            continue
        sel = months == mo
        m[sel] = X[sel] @ f["b"]
        s2[sel] = f["s2"]
    return m, s2


# ------------------------------------------------------------------ losses


def qlike(rv: np.ndarray, F: np.ndarray) -> np.ndarray:
    x = rv / F
    return x - np.log(x) - 1


def forecast_level(m: np.ndarray, s2: np.ndarray) -> np.ndarray:
    return np.exp(m + s2 / 2)


def daily_mean(x: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ud, inv = np.unique(day, return_inverse=True)
    return ud, np.bincount(inv, x) / np.bincount(inv)


# ------------------------------------------------------------------ H-RVX-3 coverage


def kupiec(miss: np.ndarray, p: float = 0.10) -> dict:
    """Unconditional coverage LR (miss rate vs p)."""
    n = len(miss)
    x = float(np.sum(miss))
    pi = x / n if n else np.nan
    if n == 0:
        return {"n": 0, "miss": np.nan, "lr": np.nan, "p": np.nan}
    ll0 = (n - x) * math.log(1 - p) + x * math.log(p)
    ll1 = (n - x) * math.log(max(1 - pi, 1e-300)) + x * math.log(max(pi, 1e-300)) if 0 < pi < 1 else 0.0
    lr = -2 * (ll0 - ll1)
    return {"n": n, "miss": pi, "lr": lr, "p": float(stats.chi2.sf(lr, 1))}


def christoffersen(miss: np.ndarray, group: np.ndarray, idx: np.ndarray) -> dict:
    """Independence LR from first-order transitions within a group (pair) between consecutive bar indices."""
    o = np.lexsort((idx, group))
    g, i, h = group[o], idx[o], miss[o].astype(int)
    cons = (g[1:] == g[:-1]) & (i[1:] == i[:-1] + 1)
    a, b = h[:-1][cons], h[1:][cons]
    n00, n01 = int(np.sum((a == 0) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    n10, n11 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 1) & (b == 1)))

    def ll(k0, k1):
        t = k0 + k1
        if t == 0 or k0 == 0 or k1 == 0:
            return 0.0
        return k0 * math.log(k0 / t) + k1 * math.log(k1 / t)
    l1 = ll(n00, n01) + ll(n10, n11)
    l0 = ll(n00 + n10, n01 + n11)
    lr = -2 * (l0 - l1)
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "lr": lr, "p": float(stats.chi2.sf(lr, 1)),
            "p_miss_after_miss": n11 / (n10 + n11) if n10 + n11 else np.nan}


def day_boot_weights(nd: int, B: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multinomial(nd, np.full(nd, 1.0 / nd), size=B).astype(float)


def coverage_error_test(miss_a: np.ndarray, miss_b: np.ndarray, day: np.ndarray, p: float = 0.10, B: int = 1999,
                        seed: int = SEED) -> dict:
    """D = |miss(a) - p| - |miss(b) - p| (> 0: b closer to nominal); UTC-day bootstrap; p = share of D* <= 0."""
    ud, inv = np.unique(day, return_inverse=True)
    sa, sb, n = np.bincount(inv, miss_a), np.bincount(inv, miss_b), np.bincount(inv).astype(float)
    d_obs = abs(sa.sum() / n.sum() - p) - abs(sb.sum() / n.sum() - p)
    W = day_boot_weights(len(ud), B, np.random.default_rng(seed))
    ra, rb, rn = W @ sa, W @ sb, W @ n
    D = np.abs(ra / rn - p) - np.abs(rb / rn - p)
    return {"D": float(d_obs), "p": float((1 + np.sum(D <= 0)) / (B + 1)), "p_opp": float((1 + np.sum(D >= 0)) / (B + 1)),
            "ci90": [float(np.quantile(D, 0.05)), float(np.quantile(D, 0.95))], "days": len(ud), "B": B}


def sharpe_noninf(a: np.ndarray, b: np.ndarray, ann: float, margin: float = 0.05, mean_block: float = 20, reps: int = 2000,
                  seed: int = 20261220) -> dict:
    """Paired stationary bootstrap of annualised Sharpe(a) - Sharpe(b); non-inferior iff share(diff* <= -margin) < 0.05."""
    from ai_trader.research import trb_core as K

    rng = np.random.default_rng(seed)
    n = len(a)
    obs = (K.sharpe(a) - K.sharpe(b)) * ann
    ds = np.empty(reps)
    for r in range(reps):
        ix = K.stat_boot_idx(n, mean_block, rng)
        ds[r] = (K.sharpe(a[ix]) - K.sharpe(b[ix])) * ann
    p_ni = float(np.mean(ds <= -margin))
    return {"diff": float(obs), "sharpe_a": K.sharpe(a) * ann, "sharpe_b": K.sharpe(b) * ann, "p_noninf": p_ni,
            "noninferior": bool(p_ni < 0.05), "p_gt": float(np.mean(ds <= 0)), "ci90": [float(np.quantile(ds, 0.05)),
                                                                                     float(np.quantile(ds, 0.95))],
            "reps": reps, "n": n}
