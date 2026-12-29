"""CORR models: missing-aware EWMA correlation, scalar DCC(1,1) by composite QML (vectorised over pairs with lfilter), and
the HAR regressions. Block CORR common definitions (bbbbc9e)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from ai_trader.research.corr import common as C

CHUNK = 48


def pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, 1)


# ====================================================================== EWMA
def ewma_corr_at(Z: np.ndarray, rows: np.ndarray, lam: float = C.EWMA_LAM) -> np.ndarray:
    """Missing-aware EWMA correlation matrices after observing each row in `rows` (len(rows) x n x n). Per entry:
    S = EWMA(m z_i z_j), W = EWMA(m), cov = S / W (m = joint presence)."""
    T, n = Z.shape
    M = np.isfinite(Z)
    X = np.where(M, Z, 0.0)
    out = np.full((len(rows), n, n), np.nan)
    bcoef, acoef = [1 - lam], [1, -lam]
    diag = np.empty((len(rows), n))
    for i in range(n):
        s = lfilter(bcoef, acoef, X[:, i] ** 2)
        w = lfilter(bcoef, acoef, M[:, i].astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            diag[:, i] = (s / w)[rows]
    iu, ju = pairs(n)
    for c0 in range(0, len(iu), CHUNK):
        ii, jj = iu[c0:c0 + CHUNK], ju[c0:c0 + CHUNK]
        m = (M[:, ii] & M[:, jj]).astype(float)
        s = lfilter(bcoef, acoef, X[:, ii] * X[:, jj], axis=0)
        w = lfilter(bcoef, acoef, m, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = (s / w)[rows]
            r = cov / np.sqrt(diag[:, ii] * diag[:, jj])
        out[:, ii, jj] = r
        out[:, jj, ii] = r
    return out


# ====================================================================== DCC
def qbar_of(Z: np.ndarray) -> np.ndarray:
    Q = C.pair_corr(Z, min_frac=0.0)
    n = Q.shape[0]
    off = Q[np.triu_indices(n, 1)]
    fill = np.nanmean(off) if np.isfinite(off).any() else 0.0
    Q = np.where(np.isfinite(Q), Q, fill)
    np.fill_diagonal(Q, 1.0)
    return Q


def _diag_q(X: np.ndarray, M: np.ndarray, a: float, b: float) -> np.ndarray:
    """Q_ii series (row t = Q for hour t, information to t - 1)."""
    P = np.where(M, X ** 2, 1.0)
    x = (1 - a - b) + a * P
    y = lfilter([1.0], [1.0, -b], x, axis=0, zi=np.full((1, X.shape[1]), b * 1.0))[0]
    Q = np.vstack([np.ones((1, X.shape[1])), y[:-1]])
    return Q


def _pair_q(X, M, Qbar, ii, jj, a, b):
    qb = Qbar[ii, jj]
    P = np.where(M[:, ii] & M[:, jj], X[:, ii] * X[:, jj], qb)
    x = (1 - a - b) * qb + a * P
    y = lfilter([1.0], [1.0, -b], x, axis=0, zi=(b * qb)[None, :])[0]
    return np.vstack([qb[None, :], y[:-1]]), y


def composite_nll(theta, X, M, Qbar) -> float:
    a, phi = theta
    b = phi - a
    Qd = _diag_q(X, M, a, b)
    iu, ju = pairs(X.shape[1])
    ll, cnt = 0.0, 0
    for c0 in range(0, len(iu), CHUNK):
        ii, jj = iu[c0:c0 + CHUNK], ju[c0:c0 + CHUNK]
        Q, _ = _pair_q(X, M, Qbar, ii, jj, a, b)
        R = np.clip(Q / np.sqrt(Qd[:, ii] * Qd[:, jj]), -0.999, 0.999)
        m = M[:, ii] & M[:, jj]
        ui, uj = X[:, ii], X[:, jj]
        om = 1 - R ** 2
        term = np.log(om) + (ui ** 2 + uj ** 2 - 2 * R * ui * uj) / om - ui ** 2 - uj ** 2
        ll += float(term[m].sum())
        cnt += int(m.sum())
    return 0.5 * ll / max(cnt, 1)


def fit_dcc(Z: np.ndarray, r0: int, r1: int) -> dict:
    """Composite-QML DCC(1,1) on rows [r0, r1) with correlation targeting on the same rows."""
    Zt = Z[r0:r1]
    Qbar = qbar_of(Zt)
    M = np.isfinite(Zt)
    X = np.where(M, Zt, 0.0)
    best = None
    for start in ((0.02, 0.98), (0.01, 0.995), (0.05, 0.95)):
        res = minimize(composite_nll, np.array(start), args=(X, M, Qbar), method="L-BFGS-B",
                       bounds=[(1e-5, 0.3), (0.5, 0.99995)])
        if best is None or res.fun < best.fun:
            best = res
    a, phi = best.x
    return {"a": float(a), "b": float(phi - a), "phi": float(phi), "nll": float(best.fun), "Qbar": Qbar, "rows": [int(r0), int(r1)],
            "converged": bool(best.success)}


def dcc_state(Z: np.ndarray, fit: dict, upto: int) -> tuple[np.ndarray, np.ndarray]:
    """Run the filter with fitted (a, b, Qbar) over rows [fit r0, upto) and return (Qd_next, Qoff_next): the Q matrix entries
    for every row t (Q_{t+1} given information to t), as arrays of shape (rows, n) and (rows, n_pairs)."""
    r0 = fit["rows"][0]
    Zt = Z[r0:upto]
    M = np.isfinite(Zt)
    X = np.where(M, Zt, 0.0)
    a, b, Qbar = fit["a"], fit["b"], fit["Qbar"]
    P = np.where(M, X ** 2, 1.0)
    yd = lfilter([1.0], [1.0, -b], (1 - a - b) + a * P, axis=0, zi=np.full((1, X.shape[1]), b))[0]
    iu, ju = pairs(X.shape[1])
    yo = np.empty((len(Zt), len(iu)))
    for c0 in range(0, len(iu), CHUNK):
        ii, jj = iu[c0:c0 + CHUNK], ju[c0:c0 + CHUNK]
        _, y = _pair_q(X, M, Qbar, ii, jj, a, b)
        yo[:, c0:c0 + len(ii)] = y
    return yd, yo


def dcc_window_mean(qd_next: np.ndarray, qo_next: np.ndarray, qbar_off: np.ndarray, phi: float, k0: int, k1: int) -> np.ndarray:
    """Per pair: mean over k = k0 .. k1 of the normalised E[Q_{t+k}] = Qbar + phi^(k-1) (Q_{t+1} - Qbar)."""
    n = len(qd_next)
    iu, ju = pairs(n)
    ks = np.arange(k0, k1 + 1)
    w = phi ** (ks - 1)
    num = qbar_off[None, :] + w[:, None] * (qo_next - qbar_off)[None, :]
    di = 1 + w[:, None] * (qd_next[iu] - 1)[None, :]
    dj = 1 + w[:, None] * (qd_next[ju] - 1)[None, :]
    R = num / np.sqrt(di * dj)
    return R.mean(0)


# ====================================================================== HAR
def har_forecasts(y: np.ndarray, X: np.ndarray, origins_ns: np.ndarray, h_days: int, eval_mask: np.ndarray, huber: bool = False,
                  min_rows: int = C.HAR_MIN_ROWS) -> tuple[np.ndarray, list]:
    """Purged expanding OLS (or Huber): at each origin d in eval_mask, fit on origins o with o + h_days <= d and finite rows."""
    day = 86_400 * 10**9
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    f = np.full(len(y), np.nan)
    coefs = []
    for t in np.flatnonzero(eval_mask):
        if not np.all(np.isfinite(X[t])):
            continue
        tr = ok & (origins_ns + h_days * day <= origins_ns[t])
        if tr.sum() < min_rows:
            continue
        if huber:
            beta = C.huber_fit(X[tr], y[tr])
        else:
            beta, _ = C.ols_fit(X[tr], y[tr])
        f[t] = beta[0] + X[t] @ beta[1:]
        coefs.append((int(t), beta.tolist(), int(tr.sum())))
    return f, coefs
