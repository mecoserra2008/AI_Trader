"""SPREADSB model ladder (registered in research/hypotheses.yaml, SPREADSB header): VECM / FAVECM / threshold VECM /
Markov-switching VECM / Engle-Granger single-equation ECM / VAR in log differences, all point in time, with h-step
forecasts of E[sum du_A], E[sum du_B] from data <= t, the edge converted to $ with expm1 (house rule: spreads are logs,
dollars via exp()), and the one-step OOS log-likelihood of the common target dz0 = du_A - beta0 du_B.

Every model shares ecmdtw.core's conventions: z = u_A - beta u_B - mu; rows used for fitting = both legs printed in t and
t-1 and all lags finite (ecmdtw.core.fit_rows); p by system BIC over 0..6 on the core design.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ai_trader.research.ecmdtw import core as E

PMAX = E.PMAX
LOG2PI = math.log(2 * math.pi)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    if x.ndim == 1:
        return np.r_[np.full(k, np.nan), x[:-k]] if k else x
    return np.vstack([np.full((k, x.shape[1]), np.nan), x[:-k]]) if k else x


@dataclass
class Model:
    kind: str  # lin | tv | ms | eg1
    beta: float
    mu: float
    p: int
    ec: bool
    bA: np.ndarray  # coefficients of the A equation on the design columns
    bB: np.ndarray
    Sigma: np.ndarray  # 2 x 2 residual covariance (lin / tv); ms: (2, 2, 2) per state
    nF: int = 0
    gamma: float = 0.0
    ms: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def kappa(self) -> float:
        if not self.ec:
            return 0.0
        return float(self.bA[1] - self.beta * self.bB[1])


# ------------------------------------------------------------------------------------------------------------ design
def design(L: E.Legs, z: np.ndarray, p: int, ec: bool, F: np.ndarray | None = None, gamma: float | None = None,
           rows: np.ndarray | None = None) -> np.ndarray:
    """Columns: 1, [z_{t-1} | z_{t-1} 1{|z|<=g}, z_{t-1} 1{|z|>g}], du_A lags 1..p, du_B lags 1..p, F (regressor at t)."""
    z1 = _shift(z, 1)
    cols = [np.ones(len(z))]
    if ec:
        if gamma is None:
            cols.append(z1)
        else:
            inside = np.abs(z1) <= gamma
            cols += [np.where(inside, z1, 0.0), np.where(inside, 0.0, z1)]
    cols += [_shift(L.duA, i) for i in range(1, p + 1)] + [_shift(L.duB, i) for i in range(1, p + 1)]
    X = np.column_stack(cols)
    if F is not None and F.shape[1]:
        X = np.column_stack([X, np.nan_to_num(F)])
    return X[rows] if rows is not None else X


def ec_cols(ec: bool, gamma: float | None) -> int:
    return 0 if not ec else (1 if gamma is None else 2)


def _ols(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def bic_p(L: E.Legs, z: np.ndarray, rows: np.ndarray, ec: bool) -> int:
    yA, yB = L.duA[rows], L.duB[rows]
    n = len(rows)
    best = None
    for q in range(PMAX + 1):
        X = design(L, z, q, ec, rows=rows)
        _, eA = _ols(yA, X)
        _, eB = _ols(yB, X)
        S = np.cov(np.vstack([eA, eB]), bias=True)
        bic = n * math.log(max(np.linalg.det(S), 1e-300)) + 2 * X.shape[1] * math.log(n)
        if best is None or bic < best[1]:
            best = (q, bic)
    return best[0]


def zvec(L: E.Legs, beta: float, train: np.ndarray) -> tuple[np.ndarray, float]:
    z0 = L.uA - beta * L.uB
    ok = train & np.isfinite(z0)
    mu = float(np.mean(z0[ok]))
    return z0 - mu, mu


def fit_linear(L: E.Legs, live: np.ndarray, train: np.ndarray, beta: float, ec: bool = True, F: np.ndarray | None = None,
               gamma: float | None = None, p: int | None = None) -> Model:
    z, mu = zvec(L, beta, train)
    rows = E.fit_rows(L, z, live, train, PMAX)
    if p is None:
        p = bic_p(L, z, rows, ec)
    X = design(L, z, p, ec, F, gamma, rows)
    bA, eA = _ols(L.duA[rows], X)
    bB, eB = _ols(L.duB[rows], X)
    S = np.cov(np.vstack([eA, eB]), bias=True)
    kind = "tv" if (ec and gamma is not None) else "lin"
    m = Model(kind, beta, mu, p, ec, bA, bB, S, nF=0 if F is None else F.shape[1], gamma=gamma or 0.0)
    m.info = {"n": int(len(rows)), "p": int(p)}
    return m


# ------------------------------------------------------------------------------------------------------------ forecasts
def _companion(m: Model) -> np.ndarray:
    """Linear models: s_t = [1, z_t, duA_t..duA_{t-P+1}, duB_t..duB_{t-P+1}], s_{t+1} = M s_t (factors excluded)."""
    P = max(m.p, 1)
    D = 2 + 2 * P
    iA, iB = 2, 2 + P
    M = np.zeros((D, D))
    M[0, 0] = 1.0
    off = 1 + ec_cols(m.ec, None)
    rows = {}
    for eq, b in (("A", m.bA), ("B", m.bB)):
        r = np.zeros(D)
        r[0] = b[0]
        if m.ec:
            r[1] = b[1]
        for i in range(m.p):
            r[iA + i] += b[off + i]
            r[iB + i] += b[off + m.p + i]
        rows[eq] = r
    M[iA], M[iB] = rows["A"], rows["B"]
    M[1] = rows["A"] - m.beta * rows["B"]
    M[1, 1] += 1.0
    for blk in (iA, iB):
        for k in range(1, P):
            M[blk + k, blk + k - 1] = 1.0
    return M


def _states(L: E.Legs, z: np.ndarray, P: int) -> np.ndarray:
    cols = [np.ones(len(z)), z] + [_shift(L.duA, k) for k in range(P)] + [_shift(L.duB, k) for k in range(P)]
    return np.nan_to_num(np.column_stack(cols))


def forecast_linear(m: Model, L: E.Legs, horizons, Fraw: np.ndarray | None = None) -> dict:
    """E[sum_{k<=h} du_A], E[sum du_B] from data <= t for every bar t. Factors: the realised raw score f_t drives the first
    step (it is the regressor of bar t + 1); E[f] = 0 afterwards."""
    z = L.uA - m.beta * L.uB - m.mu
    M = _companion(m)
    P = max(m.p, 1)
    S = _states(L, z, P)
    bad = ~np.isfinite(z)
    D = M.shape[0]
    iA, iB = 2, 2 + P
    eA, eB = np.zeros(D), np.zeros(D)
    eA[iA], eB[iB] = 1.0, 1.0
    G = None
    if m.nF and Fraw is not None:
        k0 = len(m.bA) - m.nF
        f = np.nan_to_num(Fraw[:, : m.nF])
        gA, gB = f @ m.bA[k0:], f @ m.bB[k0:]
        G = np.zeros((len(z), D))
        G[:, iA], G[:, iB], G[:, 1] = gA, gB, gA - m.beta * gB
    hs = sorted(set(int(h) for h in horizons))
    rA, rB = eA @ M, eB @ M  # e' M^k at k = 1
    vA, vB = eA.copy(), eB.copy()  # e' M^{k-1}
    wA, wB = np.zeros(D), np.zeros(D)
    uA_, uB_ = np.zeros(D), np.zeros(D)
    out = {}
    for k in range(1, hs[-1] + 1):
        wA, wB = wA + rA, wB + rB
        uA_, uB_ = uA_ + vA, uB_ + vB
        if k in hs:
            fa, fb = S @ wA, S @ wB
            if G is not None:
                fa, fb = fa + G @ uA_, fb + G @ uB_
            fa[bad], fb[bad] = np.nan, np.nan
            out[k] = (fa, fb)
        vA, vB = rA, rB
        rA, rB = rA @ M, rB @ M
    return out


def forecast_iter(m: Model, L: E.Legs, horizons, alpha_path=None) -> dict:
    """Iterate the conditional-mean skeleton (threshold VECM; Markov switching with per-bar, per-step alphas).
    alpha_path(k) -> (alphaA (n,), alphaB (n,)) for step k (ms); tv uses the band switch on the current expected z."""
    z0 = L.uA - m.beta * L.uB - m.mu
    bad = ~np.isfinite(z0)
    n, P = len(z0), m.p
    z = np.nan_to_num(z0)
    lA = np.column_stack([np.nan_to_num(_shift(L.duA, k)) for k in range(P)]) if P else np.zeros((n, 0))
    lB = np.column_stack([np.nan_to_num(_shift(L.duB, k)) for k in range(P)]) if P else np.zeros((n, 0))
    off = 1 + ec_cols(m.ec, m.gamma if m.kind == "tv" else None)
    gA, dA_ = m.bA[off: off + P], m.bA[off + P: off + 2 * P]
    gB, dB_ = m.bB[off: off + P], m.bB[off + P: off + 2 * P]
    hs = sorted(set(int(h) for h in horizons))
    cA, cB = np.zeros(n), np.zeros(n)
    out = {}
    for k in range(1, hs[-1] + 1):
        if m.kind == "tv":
            ins = np.abs(z) <= m.gamma
            aA = np.where(ins, m.bA[1], m.bA[2])
            aB = np.where(ins, m.bB[1], m.bB[2])
        else:
            aA, aB = alpha_path(k)
        mA = m.bA[0] + aA * z + (lA @ gA if P else 0.0) + (lB @ dA_ if P else 0.0)
        mB = m.bB[0] + aB * z + (lA @ gB if P else 0.0) + (lB @ dB_ if P else 0.0)
        cA, cB = cA + mA, cB + mB
        z = z + mA - m.beta * mB
        if P:
            lA = np.column_stack([mA, lA[:, :-1]])
            lB = np.column_stack([mB, lB[:, :-1]])
        if k in hs:
            fa, fb = cA.copy(), cB.copy()
            fa[bad], fb[bad] = np.nan, np.nan
            out[k] = (fa, fb)
    return out


# ------------------------------------------------------------------------------------------------------------ EG1
def fit_eg1(L: E.Legs, live: np.ndarray, train: np.ndarray) -> Model:
    ok = train & live & np.isfinite(L.uA) & np.isfinite(L.uB)
    X = np.column_stack([np.ones(ok.sum()), L.uB[ok]])
    b, _ = _ols(L.uA[ok], X)
    beta = float(b[1])
    z, mu = zvec(L, beta, train)
    dz = np.r_[np.nan, np.diff(z)]
    rows = E.fit_rows(L, z, live, train, PMAX)
    rows = rows[np.isfinite(dz[rows])]
    for i in range(1, PMAX + 2):
        rows = rows[np.isfinite(_shift(dz, i)[rows])]
    best = None
    y = dz[rows]
    for q in range(PMAX + 1):
        Xq = np.column_stack([np.ones(len(rows)), _shift(z, 1)[rows]] + [_shift(dz, i)[rows] for i in range(1, q + 1)])
        bq, e = _ols(y, Xq)
        bic = len(rows) * math.log(max(e @ e / len(rows), 1e-300)) + Xq.shape[1] * math.log(len(rows))
        if best is None or bic < best[2]:
            best = (q, bq, bic, e)
    q, bq, _, e = best
    m = Model("eg1", beta, mu, q, True, bq, np.zeros_like(bq), np.array([[e @ e / len(e)]]))
    m.info = {"n": int(len(rows)), "p": int(q), "beta_ols": beta}
    return m


def forecast_eg1(m: Model, L: E.Legs, horizons) -> dict:
    """E[sum dz] in the single-equation ECM (companion on [1, z, dz_t..dz_{t-p+1}])."""
    z = L.uA - m.beta * L.uB - m.mu
    dz = np.r_[np.nan, np.diff(z)]
    P = max(m.p, 1)
    D = 2 + P
    M = np.zeros((D, D))
    M[0, 0] = 1.0
    r = np.zeros(D)
    r[0], r[1] = m.bA[0], m.bA[1]
    for i in range(m.p):
        r[2 + i] = m.bA[2 + i]
    M[2] = r
    M[1] = r.copy()
    M[1, 1] += 1.0
    for k in range(1, P):
        M[2 + k, 2 + k - 1] = 1.0
    S = np.nan_to_num(np.column_stack([np.ones(len(z)), z] + [_shift(dz, k) for k in range(P)]))
    bad = ~np.isfinite(z)
    e = np.zeros(D)
    e[2] = 1.0
    rr, w = e @ M, np.zeros(D)
    out = {}
    hs = sorted(set(int(h) for h in horizons))
    for k in range(1, hs[-1] + 1):
        w = w + rr
        if k in hs:
            f = S @ w
            f[bad] = np.nan
            out[k] = f
        rr = rr @ M
    return out


# ------------------------------------------------------------------------------------------------------------ MS-VECM
def _n2(R: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Bivariate normal density of the rows of R (n, 2)."""
    det = max(S[0, 0] * S[1, 1] - S[0, 1] ** 2, 1e-300)
    i00, i11, i01 = S[1, 1] / det, S[0, 0] / det, -S[0, 1] / det
    q = R[:, 0] ** 2 * i00 + R[:, 1] ** 2 * i11 + 2 * R[:, 0] * R[:, 1] * i01
    return np.exp(-0.5 * q) / (2 * math.pi * math.sqrt(det))


def hamilton(f1: np.ndarray, f2: np.ndarray, Pm: np.ndarray, p0: np.ndarray, valid: np.ndarray | None = None):
    """Filtered (n, 2), predicted (n, 2) probabilities and the log-likelihood (valid rows only)."""
    n = len(f1)
    filt = np.empty((n, 2))
    pred = np.empty((n, 2))
    a, b = float(p0[0]), float(p0[1])
    P00, P01, P10, P11 = float(Pm[0, 0]), float(Pm[0, 1]), float(Pm[1, 0]), float(Pm[1, 1])
    ll = 0.0
    F1, F2 = f1.tolist(), f2.tolist()
    V = [True] * n if valid is None else valid.tolist()
    for t in range(n):
        q0, q1 = a * P00 + b * P10, a * P01 + b * P11
        pred[t, 0], pred[t, 1] = q0, q1
        if V[t]:
            u0, u1 = q0 * F1[t], q1 * F2[t]
            c = u0 + u1
            if c > 0 and c == c:
                a, b = u0 / c, u1 / c
                ll += math.log(c)
            else:
                a, b = q0, q1
        else:
            a, b = q0, q1
        filt[t, 0], filt[t, 1] = a, b
    return filt, pred, ll


def kim(filt: np.ndarray, pred: np.ndarray, Pm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed probabilities and the summed joint transition counts N[i, j] = sum_t P(s_{t-1}=i, s_t=j | all)."""
    n = len(filt)
    sm = np.empty_like(filt)
    sm[-1] = filt[-1]
    N = np.zeros((2, 2))
    for t in range(n - 2, -1, -1):
        r0 = sm[t + 1, 0] / max(pred[t + 1, 0], 1e-300)
        r1 = sm[t + 1, 1] / max(pred[t + 1, 1], 1e-300)
        j00, j01 = filt[t, 0] * Pm[0, 0] * r0, filt[t, 0] * Pm[0, 1] * r1
        j10, j11 = filt[t, 1] * Pm[1, 0] * r0, filt[t, 1] * Pm[1, 1] * r1
        sm[t, 0], sm[t, 1] = j00 + j01, j10 + j11
        N[0, 0] += j00
        N[0, 1] += j01
        N[1, 0] += j10
        N[1, 1] += j11
    return sm, N


def fit_ms(L: E.Legs, live: np.ndarray, train: np.ndarray, beta: float, p: int, iters: int = 50, tol: float = 1e-6) -> Model:
    """2-state MS-VECM: alpha_A, alpha_B and Sigma switch; intercepts and lags common. Approximate EM (equation-by-equation
    weighted LS in the M step)."""
    z, mu = zvec(L, beta, train)
    rows = E.fit_rows(L, z, live, train, PMAX)
    Xf = design(L, z, p, True, rows=rows)  # [1, z1, lags]
    Xc = np.delete(Xf, 1, 1)
    z1 = Xf[:, 1]
    Y = np.column_stack([L.duA[rows], L.duB[rows]])
    n = len(rows)
    lin = [_ols(Y[:, j], Xf)[0] for j in range(2)]
    e0 = Y - np.column_stack([Xf @ lin[0], Xf @ lin[1]])
    S0 = np.cov(e0.T, bias=True)
    bc = [np.delete(lin[j], 1) for j in range(2)]
    al = np.array([[lin[0][1] * 1.5, lin[1][1] * 1.5], [lin[0][1] * 0.5, lin[1][1] * 0.5]])  # (state, eq)
    Sg = np.array([S0 * 0.5, S0 * 2.0])
    Pm = np.array([[0.98, 0.02], [0.05, 0.95]])
    p0 = np.array([0.7, 0.3])
    llp = -np.inf
    hist = []
    for it in range(iters):
        R = [Y - np.column_stack([Xc @ bc[0] + al[s, 0] * z1, Xc @ bc[1] + al[s, 1] * z1]) for s in range(2)]
        f1, f2 = _n2(R[0], Sg[0]), _n2(R[1], Sg[1])
        filt, pred, ll = hamilton(f1, f2, Pm, p0)
        sm, N = kim(filt, pred, Pm)
        hist.append(ll / n)
        # M step
        for j in range(2):
            Xs = np.vstack([np.column_stack([Xc, z1, np.zeros(n)]), np.column_stack([Xc, np.zeros(n), z1])])
            w = np.r_[sm[:, 0] / Sg[0][j, j], sm[:, 1] / Sg[1][j, j]]
            ys = np.r_[Y[:, j], Y[:, j]]
            sw = np.sqrt(np.maximum(w, 0))
            b, *_ = np.linalg.lstsq(Xs * sw[:, None], ys * sw, rcond=None)
            bc[j] = b[: Xc.shape[1]]
            al[0, j], al[1, j] = b[-2], b[-1]
        for s in range(2):
            Rs = Y - np.column_stack([Xc @ bc[0] + al[s, 0] * z1, Xc @ bc[1] + al[s, 1] * z1])
            ws = sm[:, s]
            Sg[s] = (Rs * ws[:, None]).T @ Rs / max(ws.sum(), 1e-12) + np.eye(2) * 1e-14
        Pm = N / np.maximum(N.sum(1, keepdims=True), 1e-300)
        Pm = np.clip(Pm, 1e-4, 1 - 1e-4)
        Pm = Pm / Pm.sum(1, keepdims=True)
        p0 = sm[0]
        if abs(ll - llp) / n < tol:
            break
        llp = ll
    # label state 0 = the faster-correcting state (more negative kappa)
    kap = al[:, 0] - beta * al[:, 1]
    if kap[1] < kap[0]:
        al, Sg, Pm, p0 = al[::-1].copy(), Sg[::-1].copy(), Pm[::-1, ::-1].copy(), p0[::-1].copy()
        kap = kap[::-1]
    bA = np.r_[bc[0][0], 0.0, bc[0][1:]]
    bB = np.r_[bc[1][0], 0.0, bc[1][1:]]
    m = Model("ms", beta, mu, p, True, bA, bB, Sg.copy())
    m.ms = {"alpha": al.copy(), "P": Pm.copy(), "p0": p0.copy(), "kappa": kap.tolist(),
            "ll_per_obs": hist[-1] if hist else None, "iters": len(hist)}
    m.info = {"n": int(n), "p": int(p), "ergodic_fast": float(Pm[1, 0] / (Pm[0, 1] + Pm[1, 0]))}
    return m


def ms_filter_all(m: Model, L: E.Legs, live: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal filtered and predicted state probabilities on every bar (no update where a row is unusable)."""
    z = L.uA - m.beta * L.uB - m.mu
    Xf = design(L, z, m.p, True)
    valid = np.isfinite(Xf).all(1) & np.isfinite(L.duA) & np.isfinite(L.duB) & live & np.r_[False, live[:-1]]
    Xf = np.nan_to_num(Xf)
    Y = np.column_stack([np.nan_to_num(L.duA), np.nan_to_num(L.duB)])
    al = m.ms["alpha"]
    base = np.column_stack([Xf @ m.bA, Xf @ m.bB])  # alpha column is 0 in bA / bB
    z1 = Xf[:, 1]
    f = []
    for s in range(2):
        R = Y - base - np.column_stack([al[s, 0] * z1, al[s, 1] * z1])
        f.append(_n2(R, m.Sigma[s]))
    filt, pred, _ = hamilton(f[0], f[1], m.ms["P"], m.ms["p0"], valid)
    return filt, pred


def forecast_ms(m: Model, L: E.Legs, live: np.ndarray, horizons) -> tuple[dict, np.ndarray, np.ndarray]:
    filt, pred = ms_filter_all(m, L, live)
    Pm = m.ms["P"]
    al = m.ms["alpha"]
    st = {"k": 0, "pk": filt.copy()}

    def path(k):  # called with k = 1, 2, ... in order
        while st["k"] < k:
            st["pk"] = st["pk"] @ Pm
            st["k"] += 1
        pk = st["pk"]
        return pk @ al[:, 0], pk @ al[:, 1]

    return forecast_iter(m, L, horizons, alpha_path=path), filt, pred


# ------------------------------------------------------------------------------------------------------------ likelihood
def oos_loglik(m: Model, L: E.Legs, live: np.ndarray, test: np.ndarray, beta0: float, F: np.ndarray | None = None,
               pred: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(rows, log-density) of dz0 = du_A - beta0 du_B at test bars where both legs printed in t and t-1."""
    z = L.uA - m.beta * L.uB - m.mu
    gam = m.gamma if m.kind == "tv" else None
    X = design(L, z, m.p, m.ec, F if m.nF else None, gam)
    y = L.duA - beta0 * L.duB
    ok = test & live & np.r_[False, live[:-1]] & np.isfinite(X).all(1) & np.isfinite(y)
    rows = np.flatnonzero(ok)
    Xr = X[rows]
    if m.kind == "ms":
        al = m.ms["alpha"]
        z1 = Xr[:, 1]
        dens = np.zeros(len(rows))
        for s in range(2):
            mean = Xr @ m.bA + al[s, 0] * z1 - beta0 * (Xr @ m.bB + al[s, 1] * z1)
            S = m.Sigma[s]
            v = S[0, 0] - 2 * beta0 * S[0, 1] + beta0 ** 2 * S[1, 1]
            dens += pred[rows, s] * np.exp(-0.5 * (y[rows] - mean) ** 2 / v) / math.sqrt(2 * math.pi * v)
        return rows, np.log(np.maximum(dens, 1e-300))
    mean = Xr @ m.bA - beta0 * (Xr @ m.bB)
    S = m.Sigma
    v = S[0, 0] - 2 * beta0 * S[0, 1] + beta0 ** 2 * S[1, 1]
    return rows, -0.5 * (LOG2PI + math.log(v) + (y[rows] - mean) ** 2 / v)


# ------------------------------------------------------------------------------------------------------------ tests
def johansen_trace(L: E.Legs, live: np.ndarray, mask: np.ndarray, step: int = 3) -> dict:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    ok = mask & live & np.isfinite(L.uA) & np.isfinite(L.uB)
    Y = np.column_stack([L.uA[ok], L.uB[ok]])[::step]
    if len(Y) < 50:
        return {"reject_r0": False, "n": int(len(Y))}
    r = coint_johansen(Y, det_order=0, k_ar_diff=1)
    return {"trace_r0": float(r.lr1[0]), "cv95_r0": float(r.cvt[0, 1]), "reject_r0": bool(r.lr1[0] > r.cvt[0, 1]),
            "beta": float(-r.evec[1, 0] / r.evec[0, 0]), "n": int(len(Y))}


def hac_alphas(L: E.Legs, live: np.ndarray, mask: np.ndarray, beta: float, p: int, dummies: dict | None = None) -> dict:
    """HAC t of alpha_A, alpha_B (optionally alpha x session dummies) in the linear VECM on the mask."""
    import statsmodels.api as sm

    z, mu = zvec(L, beta, mask)
    rows = E.fit_rows(L, z, live, mask, PMAX)
    X = design(L, z, p, True, rows=rows)
    names = ["c", "alpha"]
    if dummies:
        z1 = X[:, 1]
        X = np.delete(X, 1, 1)
        names = ["c"]
        add = []
        for k, d in dummies.items():
            add.append(z1 * d[rows])
            names.append(f"alpha_{k}")
        X = np.column_stack([X[:, :1]] + add + [X[:, 1:]])
    n = len(rows)
    lag = int(math.floor(4 * (n / 100) ** (2 / 9)))
    out = {"n": n, "nw_lag": lag, "p": p, "beta": beta}
    for eq, y in (("A", L.duA[rows]), ("B", L.duB[rows])):
        r = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
        for j, nm in enumerate(names[1:], start=1):
            out[f"{nm}_{eq}"] = float(r.params[j])
            out[f"t_{nm}_{eq}"] = float(r.tvalues[j])
    return out


def irf_z(m: Model, L: E.Legs, live: np.ndarray, mask: np.ndarray, horizons=(1, 12, 48, 288), nboot: int = 200,
          block: int = 288, seed: int = 20261210, deep: str = "B") -> dict:
    """Orthogonalised (Cholesky, deep leg first) response of the spread z to a 1-sd shock of each leg, with a fixed-design
    moving-block residual bootstrap of the coefficients (90 % bands). Linear model without factors."""
    z, _ = zvec(L, m.beta, mask)
    rows = E.fit_rows(L, z, live, mask, PMAX)
    X = design(L, z, m.p, m.ec, rows=rows)
    Y = np.column_stack([L.duA[rows], L.duB[rows]])
    B = np.column_stack([m.bA[: X.shape[1]], m.bB[: X.shape[1]]])
    Ehat = Y - X @ B
    rng = np.random.default_rng(seed)
    H = max(horizons)

    def resp(bA, bB, S):
        mm = Model("lin", m.beta, m.mu, m.p, m.ec, bA, bB, S)
        M = _companion(mm)
        P = max(m.p, 1)
        iA, iB = 2, 2 + P
        order = (iB, iA) if deep == "B" else (iA, iB)
        Sx = S[[1, 0]][:, [1, 0]] if deep == "B" else S
        Lc = np.linalg.cholesky(Sx + np.eye(2) * 1e-18)
        out = {}
        for j, leg in enumerate(("deep", "thin")):
            imp = Lc[:, j]  # impact on (deep, thin) returns
            s = np.zeros(M.shape[0])
            s[order[0]], s[order[1]] = imp[0], imp[1]
            dA, dB = s[iA], s[iB]
            s[1] = dA - m.beta * dB
            path = {0: s[1]}
            for h in range(1, H + 1):
                s = M @ s
                path[h] = s[1]
            out[leg] = [path[h] for h in horizons]
        return out

    base = resp(m.bA, m.bB, m.Sigma)
    n = len(rows)
    draws = {"deep": [], "thin": []}
    nb = int(math.ceil(n / block))
    for _ in range(nboot):
        st = rng.integers(0, max(n - block, 1), nb)
        ix = np.concatenate([np.arange(s, min(s + block, n)) for s in st])[:n]
        Ys = X @ B + Ehat[ix]
        bA, *_ = np.linalg.lstsq(X, Ys[:, 0], rcond=None)
        bB, *_ = np.linalg.lstsq(X, Ys[:, 1], rcond=None)
        Es = Ys - X @ np.column_stack([bA, bB])
        r = resp(bA, bB, np.cov(Es.T, bias=True))
        for k in draws:
            draws[k].append(r[k])
    out = {"horizons": list(horizons)}
    for k in draws:
        a = np.array(draws[k])
        out[k] = {"irf": base[k], "p05": np.percentile(a, 5, 0).tolist(), "p95": np.percentile(a, 95, 0).tolist()}
    return out
