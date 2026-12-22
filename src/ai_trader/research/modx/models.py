"""MODX stage-1 models: Kalman (local level, local linear trend, time-varying-beta regression), Kim (1994) switching
local level, Gaussian / Student-t HMM (EM with restarts, nu estimated), MS-AR(1) and TVTP Markov-switching regression.

Common interface (all models work on an observation series o_t observed at the close of t):
    m = Model(**variant_kwargs).fit(o_train, X_train)          # X = covariates aligned with o (row t known at t)
    mix, extra = m.predict(o_full, X_full)                     # mix row t = predictive of o_{t+1} given o_{<=t}
`extra` holds filtered state probabilities ('filt', (T, K)) for discrete-state models and 'drift' (predictive mean)
for every model. Filtering only - never smoothed states (no look-ahead). Parameters are frozen at fit time.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import optimize, special, stats

from ai_trader.research.modx.harness import Mixture

LOG2PI = math.log(2 * math.pi)


def _nanvar(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanvar(x)) if np.isfinite(x).sum() > 2 else 1.0


def _shift_pred(fc: np.ndarray) -> np.ndarray:
    """statsmodels one-step forecasts are aligned with the observation they predict; row t must hold the forecast of
    t+1 -> shift up by one (last row NaN)."""
    out = np.full_like(fc, np.nan, dtype=float)
    out[:-1] = fc[1:]
    return out


# ====================================================================================================== Kalman (statsmodels)
class LocalLevel:
    """o_t = mu_t + e_t, mu_t = mu_{t-1} + eta_t (Gaussian). est 'mle' or 'fixed' (q = sigma2_eta / sigma2_e fixed)."""

    name = "kalman_ll"

    def __init__(self, est: str = "mle", q: float = 1e-4):
        self.est, self.q = est, q
        self.info: dict = {}

    def fit(self, o, X=None):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        o = np.asarray(o, float)
        if self.est == "fixed":
            v = _nanvar(o)
            self.params = np.array([v, self.q * v])
            self.info = {"converged": True, "fixed": True}
            return self
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = UnobservedComponents(o, level="llevel")
            res = mod.fit(disp=False, method="lbfgs", maxiter=200)
        self.params = np.asarray(res.params)
        v = self.params
        self.info = {"converged": bool(res.mle_retvals.get("converged", True)), "llf": float(res.llf), "params": v.tolist(),
                     "snr": float(v[1] / max(v[0], 1e-12)), "boundary": bool(v[1] < 1e-8 * max(v[0], 1e-12))}
        return self

    def predict(self, o, X=None):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = UnobservedComponents(np.asarray(o, float), level="llevel").filter(self.params)
        m = _shift_pred(r.forecasts[0])
        v = _shift_pred(r.forecasts_error_cov[0, 0])
        return _gauss(m, v), {"drift": m}


class LocalLinearTrend:
    """o_t = mu_t + e_t, mu_t = mu_{t-1} + b_{t-1} + eta_t, b_t = b_{t-1} + zeta_t. Prediction is of o_{t+1};
    the runner converts to the next return. est 'fixed' = smooth trend (sigma2_eta = 0, sigma2_zeta = q sigma2_e)."""

    name = "kalman_llt"

    def __init__(self, est: str = "mle", q: float = 1e-6):
        self.est, self.q = est, q
        self.info = {}

    def fit(self, o, X=None):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        o = np.asarray(o, float)
        if self.est == "fixed":
            v = _nanvar(np.diff(o))
            self.params = np.array([v, 0.0, self.q * v])
            self.info = {"converged": True, "fixed": True}
            return self
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = UnobservedComponents(o, level="lltrend").fit(disp=False, method="lbfgs", maxiter=300)
        self.params = np.asarray(res.params)
        v = self.params
        self.info = {"converged": bool(res.mle_retvals.get("converged", True)), "llf": float(res.llf), "params": v.tolist(),
                     "boundary_trend": bool(v[2] < 1e-10 * max(v[0], 1e-12))}
        return self

    def predict(self, o, X=None):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = UnobservedComponents(np.asarray(o, float), level="lltrend").filter(self.params)
        m = _shift_pred(r.forecasts[0])
        v = _shift_pred(r.forecasts_error_cov[0, 0])
        return _gauss(m, v), {"drift": m - np.asarray(o, float)}


def _tvreg_class():
    from statsmodels.tsa.statespace.mlemodel import MLEModel

    class TVReg(MLEModel):
        """o_t = x_t' beta_t + e_t, beta_t = beta_{t-1} + w_t, W diagonal (random-walk coefficients)."""

        def __init__(self, endog, exog, init_var: float = 1.0):
            exog = np.asarray(exog, float)
            endog = np.asarray(endog, float).copy()
            bad = ~np.isfinite(exog).all(axis=1)
            endog[bad] = np.nan
            exog = np.where(np.isfinite(exog), exog, 0.0)
            k = exog.shape[1]
            super().__init__(endog, k_states=k, initialization="known", initial_state=np.zeros(k),
                             initial_state_cov=np.eye(k) * init_var)
            self.k = k
            self["design"] = exog.T[None, :, :]
            self["transition"] = np.eye(k)
            self["selection"] = np.eye(k)
            self._v = _nanvar(endog)

        @property
        def param_names(self):
            return ["sigma2.e"] + [f"sigma2.b{i}" for i in range(self.k)]

        @property
        def start_params(self):
            return np.r_[self._v, np.full(self.k, 1e-4 * self._v)]

        def transform_params(self, u):
            return np.asarray(u) ** 2

        def untransform_params(self, c):
            return np.sqrt(np.abs(c))

        def update(self, params, **kw):
            params = super().update(params, **kw)
            self["obs_cov", 0, 0] = params[0]
            self["state_cov"] = np.diag(params[1:])

    return TVReg


class TVBeta:
    """Time-varying-coefficient regression by Kalman filter. X columns are the regressors x_t (known at t-1: the
    runner passes lagged features). est 'mle' or 'fixed' (W = q * var(o) I)."""

    name = "kalman_tvb"

    def __init__(self, est: str = "mle", q: float = 1e-5):
        self.est, self.q = est, q
        self.info = {}

    def fit(self, o, X):
        TVReg = _tvreg_class()
        mod = TVReg(o, X)
        if self.est == "fixed":
            v = mod._v
            self.params = np.r_[v, np.full(mod.k, self.q * v)]
            self.info = {"converged": True, "fixed": True}
            return self
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = mod.fit(disp=False, method="lbfgs", maxiter=200)
        self.params = np.asarray(res.params)
        self.info = {"converged": bool(res.mle_retvals.get("converged", True)), "llf": float(res.llf), "params": self.params.tolist(),
                     "boundary": int(np.sum(self.params[1:] < 1e-10 * max(self.params[0], 1e-12)))}
        return self

    def predict(self, o, X):
        TVReg = _tvreg_class()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = TVReg(o, X).filter(self.params)
        m = _shift_pred(r.forecasts[0])
        v = _shift_pred(r.forecasts_error_cov[0, 0])
        return _gauss(m, v), {"drift": m}


def _gauss(m, v) -> Mixture:
    m = np.asarray(m, float)[:, None]
    s = np.sqrt(np.maximum(np.asarray(v, float), 1e-12))[:, None]
    return Mixture(np.ones_like(m), np.nan_to_num(m), np.nan_to_num(s, nan=1.0), np.full_like(m, np.inf))


# ====================================================================================================== Kim switching LL
def kim_filter(theta: np.ndarray, y: np.ndarray, p0_var: float = 10.0, keep: bool = False):
    """Vectorised Kim (1994) filter of a 2-regime switching local level, for a POPULATION of parameter vectors.

    theta (N, 6) = [log R0, log R1, log Q0, log Q1, logit p00, logit p11]; y (T,) or (N, T) (one series per member).
    Model: y_t = mu_t + e_t, e ~ N(0, R_{S_t}); mu_t = mu_{t-1} + w_t, w ~ N(0, Q_{S_t}); S Markov (p00, p11).
    Returns loglik (N,), and if keep: per-step predictive mixture of y_{t+1} (weights (T,4), means, vars) and the
    filtered regime probabilities (T, 2) for member 0.
    """
    theta = np.atleast_2d(theta)
    N = theta.shape[0]
    Y = np.broadcast_to(np.asarray(y, float), (N, np.shape(y)[-1]))
    T = Y.shape[1]
    R = np.exp(theta[:, 0:2])
    Q = np.exp(theta[:, 2:4])
    p00, p11 = special.expit(theta[:, 4]), special.expit(theta[:, 5])
    Pi = np.stack([np.stack([p00, 1 - p00], 1), np.stack([1 - p11, p11], 1)], 1)     # (N, i, j)
    st = (1 - p11) / np.maximum(2 - p00 - p11, 1e-12)
    pr = np.stack([st, 1 - st], 1)                                                  # Pr(S_{t-1}=i | t-1)
    a = np.zeros((N, 2))
    P = np.full((N, 2), p0_var)
    ll = np.zeros(N)
    if keep:
        W = np.full((T, 4), np.nan)
        M = np.full((T, 4), np.nan)
        V = np.full((T, 4), np.nan)
        F_ = np.full((T, 2), np.nan)
    for t in range(T):
        yt = Y[:, t]
        pre = pr[:, :, None] * Pi                                                   # (N, i, j)
        aij = np.broadcast_to(a[:, :, None], (N, 2, 2))
        Pij = P[:, :, None] + Q[:, None, :]
        if np.isfinite(yt).all():
            Fij = Pij + R[:, None, :]
            v = yt[:, None, None] - aij
            lij = -0.5 * (LOG2PI + np.log(Fij) + v * v / Fij)
            mx = lij.max(axis=(1, 2), keepdims=True)
            jw = pre * np.exp(lij - mx)
            s = jw.sum(axis=(1, 2))
            ll += np.log(np.maximum(s, 1e-300)) + mx[:, 0, 0]
            post = jw / np.maximum(s[:, None, None], 1e-300)
            K = Pij / Fij
            au = aij + K * v
            Pu = Pij * (1 - K)
        else:
            post, au, Pu = pre, aij, Pij
        prj = post.sum(axis=1)                                                      # (N, j)
        wgt = post / np.maximum(prj[:, None, :], 1e-300)
        a = (wgt * au).sum(axis=1)
        P = (wgt * (Pu + (au - a[:, None, :]) ** 2)).sum(axis=1)
        pr = prj
        if keep:
            w = (pr[0][:, None] * Pi[0]).ravel()                                    # (i, j) flattened
            W[t] = w
            M[t] = np.repeat(a[0], 2)
            V[t] = (P[0][:, None] + Q[0][None, :] + R[0][None, :]).ravel()
            F_[t] = pr[0]
    if keep:
        return ll, (W, M, V, F_)
    return ll


class KimSwitchingLL:
    """2-regime switching local level estimated by MLE with lockstep BFGS from several random starts, gradients by
    central differences evaluated in one vectorised filter pass."""

    name = "kim_ll"

    def __init__(self, n_starts: int = 3, maxiter: int = 60, seed: int = 0):
        self.n_starts, self.maxiter, self.seed = n_starts, maxiter, seed
        self.info = {}

    def fit(self, o, X=None):
        o = np.asarray(o, float)
        o = o[np.argmax(np.isfinite(o)):]
        v = _nanvar(o)
        rng = np.random.default_rng(self.seed)
        # screening population: 48 random parameter vectors around plausible values, keep the best n_starts
        lv = math.log(v)
        pop = np.c_[lv + rng.uniform(-2.0, 0.0, 48), lv + rng.uniform(0.0, 1.5, 48), lv + rng.uniform(-12, -5, 48),
                    lv + rng.uniform(-10, -3, 48), rng.uniform(2.0, 5.0, 48), rng.uniform(1.0, 4.0, 48)]
        f0 = kim_filter(pop, o)
        starts = pop[np.argsort(-f0)[: self.n_starts]]
        best, lls = self._bfgs(starts, o)
        k = int(np.argmax(lls))
        th = best[k]
        if th[0] > th[1]:                    # order regimes: 0 = low observation noise
            th = th[[1, 0, 3, 2, 5, 4]]
        self.theta = th
        self.info = {"llf": float(lls[k]), "start_llfs": [float(x) for x in lls], "theta": th.tolist(),
                     "p00": float(special.expit(th[4])), "p11": float(special.expit(th[5])),
                     "R": np.exp(th[:2]).tolist(), "Q": np.exp(th[2:4]).tolist(),
                     "restart_spread": float(np.max(lls) - np.min(lls))}
        return self

    def _bfgs(self, starts: np.ndarray, y: np.ndarray):
        """Lockstep BFGS for all starts: one vectorised pass for the central-difference gradients, one for a grid of
        step lengths (backtracking without extra passes). Initial / reset inverse Hessian = I / ||g|| (scale-aware)."""
        S, d = starts.shape
        h = 1e-4
        x = starts.copy()
        alphas = np.array([1.0, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4])
        E = np.eye(d)

        def f_and_g(xs):
            pts = [xs] + [xs + h * E[i] for i in range(d)] + [xs - h * E[i] for i in range(d)]
            ll = kim_filter(np.concatenate(pts), y).reshape(2 * d + 1, S)
            f = -ll[0]
            g = -(ll[1:d + 1] - ll[d + 1:]).T / (2 * h)
            return f, g

        f, g = f_and_g(x)
        H0 = lambda gs: np.eye(d) / max(np.linalg.norm(gs), 1.0)
        H = np.stack([H0(g[s]) for s in range(S)])
        active = np.ones(S, bool)
        for _ in range(self.maxiter):
            p = -np.einsum("sij,sj->si", H, g)
            cand = np.concatenate([x + a * p for a in alphas])
            fc = -kim_filter(cand, y).reshape(len(alphas), S)
            fc = np.where(np.isfinite(fc), fc, np.inf)
            j = np.argmin(fc, axis=0)
            fnew = fc[j, np.arange(S)]
            improve = active & (fnew < f - 1e-7 * np.maximum(1.0, np.abs(f)))
            if not improve.any():
                break
            xn = np.where(improve[:, None], x + alphas[j][:, None] * p, x)
            fn, gn = f_and_g(xn)
            for s in range(S):
                if not improve[s]:
                    if np.allclose(H[s], H0(g[s])):
                        active[s] = False      # converged / stuck even with a fresh scaled-gradient step
                    H[s] = H0(g[s])
                    continue
                sv, yv = xn[s] - x[s], gn[s] - g[s]
                sy = sv @ yv
                if sy > 1e-10:
                    rho = 1.0 / sy
                    I = np.eye(d)
                    H[s] = (I - rho * np.outer(sv, yv)) @ H[s] @ (I - rho * np.outer(yv, sv)) + rho * np.outer(sv, sv)
            x, f, g = xn, fn, gn
        return x, -f

    def predict(self, o, X=None):
        o = np.asarray(o, float)
        _, (W, M, V, F_) = kim_filter(self.theta[None], o, keep=True)
        mix = Mixture(W, np.nan_to_num(M), np.sqrt(np.nan_to_num(V, nan=1.0)), np.full_like(W, np.inf))
        return mix, {"drift": mix.mean(), "filt": F_}


# ====================================================================================================== HMM (EM)
def _emis_logpdf(o: np.ndarray, mu, sd, nu) -> np.ndarray:
    x = (o[:, None] - mu[None]) / sd[None]
    g = ~np.isfinite(nu)
    nu_ = np.where(g, 30.0, nu)
    lp = np.where(g[None], -0.5 * (LOG2PI + x * x), stats.t.logpdf(x, nu_[None]))
    return lp - np.log(sd)[None]


def _nu_update(gam: np.ndarray, u: np.ndarray, nu_old: float, lo: float = 3.0, hi: float = 200.0) -> float:
    """ECME-style update of the Student-t df for one state (Peel & McLachlan 2000)."""
    w = gam.sum()
    if w < 5:
        return nu_old
    c = (gam * (np.log(u) - u)).sum() / w + special.digamma((nu_old + 1) / 2) - math.log((nu_old + 1) / 2)

    def eq(nu):
        return -special.digamma(nu / 2) + math.log(nu / 2) + 1 + c

    a, b = eq(lo), eq(hi)
    if a * b > 0:
        return lo if abs(a) < abs(b) else hi
    return float(optimize.brentq(eq, lo, hi, xtol=1e-3))


class HMM:
    """K-state HMM with Gaussian (dist='g') or Student-t (dist='t', nu estimated per state, floor 3) emissions on a
    scalar series. EM (Baum-Welch / ECM) with n_starts random initialisations, best training log-likelihood kept."""

    name = "hmm"

    def __init__(self, K: int = 2, dist: str = "g", n_starts: int = 5, max_iter: int = 200, tol: float = 1e-5, seed: int = 0,
                 kappa_frac: float = 0.0):
        self.K, self.dist, self.n_starts, self.max_iter, self.tol, self.seed = K, dist, n_starts, max_iter, tol, seed
        self.kappa_frac = kappa_frac          # sticky Dirichlet prior: kappa = kappa_frac x T pseudo-counts on the diagonal (MAP-EM)
        self.info = {}

    def n_params(self) -> int:
        K = self.K
        return (K - 1) + K * (K - 1) + 2 * K + (K if self.dist == "t" else 0)

    def _em(self, o, rng):
        from hmmlearn import _hmmc

        K, T = self.K, len(o)
        qs = np.sort(rng.uniform(0.1, 0.9, K))
        mu = np.quantile(o, qs) * rng.uniform(0.2, 1.0)
        sd = np.std(o) * np.sort(rng.uniform(0.5, 1.6, K))
        nu = np.full(K, 6.0) if self.dist == "t" else np.full(K, np.inf)
        A = np.full((K, K), 0.05 / max(K - 1, 1))
        np.fill_diagonal(A, 0.95)
        A = A * rng.uniform(0.9, 1.1, (K, K))
        A /= A.sum(1, keepdims=True)
        pi = np.full(K, 1.0 / K)
        prev = -np.inf
        it = 0
        for it in range(self.max_iter):
            lf = _emis_logpdf(o, mu, sd, nu)
            llf, fwd = _hmmc.forward_log(pi, A, lf)
            bwd = _hmmc.backward_log(pi, A, lf)
            lg = fwd + bwd
            lg -= lg.max(1, keepdims=True)
            gam = np.exp(lg)
            gam /= gam.sum(1, keepdims=True)
            xi = np.exp(_hmmc.compute_log_xi_sum(fwd, A, bwd, lf))
            pi = np.maximum(gam[0], 1e-6)
            pi /= pi.sum()
            A = np.maximum(xi + np.eye(K) * self.kappa_frac * T, 1e-8)
            A /= A.sum(1, keepdims=True)
            if self.dist == "t":
                x = (o[:, None] - mu[None]) / sd[None]
                u = (nu[None] + 1) / (nu[None] + x * x)
                gu = gam * u
                mu = (gu * o[:, None]).sum(0) / np.maximum(gu.sum(0), 1e-12)
                sd = np.sqrt(np.maximum((gu * (o[:, None] - mu[None]) ** 2).sum(0) / np.maximum(gam.sum(0), 1e-12), 1e-8))
                nu = np.array([_nu_update(gam[:, k], u[:, k], nu[k]) for k in range(K)])
            else:
                w = np.maximum(gam.sum(0), 1e-12)
                mu = (gam * o[:, None]).sum(0) / w
                sd = np.sqrt(np.maximum((gam * (o[:, None] - mu[None]) ** 2).sum(0) / w, 1e-8))
            if abs(llf - prev) < self.tol * max(1.0, abs(llf)) * 1e-2:
                break
            prev = llf
        lf = _emis_logpdf(o, mu, sd, nu)
        llf, _ = _hmmc.forward_log(pi, A, lf)
        obj = float(llf) + self.kappa_frac * T * float(np.sum(np.log(np.diag(A))))     # MAP objective (= llf when kappa 0)
        return {"llf": float(llf), "obj": obj, "mu": mu, "sd": sd, "nu": nu, "A": A, "pi": pi, "iters": it + 1,
                "converged": it + 1 < self.max_iter}

    def fit(self, o, X=None):
        o = np.asarray(o, float)
        o = o[np.isfinite(o)]
        rng = np.random.default_rng(self.seed)
        runs = [self._em(o, rng) for _ in range(self.n_starts)]
        lls = np.array([r["obj"] for r in runs])
        b = runs[int(np.argmax(lls))]
        order = np.argsort(b["sd"])                          # states ordered by emission scale (0 = calm)
        self.mu, self.sd, self.nu = b["mu"][order], b["sd"][order], b["nu"][order]
        self.A, self.pi = b["A"][np.ix_(order, order)], b["pi"][order]
        T = len(o)
        k = self.n_params()
        self.info = {"llf": b["llf"], "obj": b["obj"], "bic": -2 * b["llf"] + k * math.log(T), "aic": -2 * b["llf"] + 2 * k, "k": k,
                     "start_llfs": lls.tolist(), "restart_gain_first": float(lls.max() - lls[0]),
                     "restart_spread": float(lls.max() - lls.min()), "converged": bool(b["converged"]), "iters": b["iters"],
                     "mu": self.mu.tolist(), "sd": self.sd.tolist(), "nu": self.nu.tolist(),
                     "durations": (1.0 / np.maximum(1 - np.diag(self.A), 1e-9)).tolist(),
                     "nu_at_floor": bool(self.dist == "t" and np.any(self.nu <= 3.0 + 1e-6))}
        return self

    def filtered(self, o) -> np.ndarray:
        """Filtered state probabilities Pr(S_t | o_{<=t}); NaN observations carry the prediction forward."""
        o = np.asarray(o, float)
        lf = _emis_logpdf(np.nan_to_num(o), self.mu, self.sd, self.nu)
        lf[~np.isfinite(o)] = 0.0
        from hmmlearn import _hmmc

        _, fwd = _hmmc.forward_log(self.pi, self.A, lf)
        fwd -= fwd.max(1, keepdims=True)
        p = np.exp(fwd)
        return p / p.sum(1, keepdims=True)

    def predict(self, o, X=None):
        filt = self.filtered(o)
        w = filt @ self.A
        T = len(w)
        mix = Mixture(w, np.broadcast_to(self.mu, (T, self.K)), np.broadcast_to(self.sd, (T, self.K)),
                      np.broadcast_to(self.nu, (T, self.K)))
        return mix, {"drift": mix.mean(), "filt": filt}


# ====================================================================================================== statsmodels MS
class MSAR1:
    """Hamilton MS-AR(1): o_t - mu_{S_t} = phi_{S_t} (o_{t-1} - mu_{S_{t-1}}) + sigma_{S_t} e_t, 2 regimes, Gaussian,
    statsmodels MLE with `search_reps` random restarts."""

    name = "msar1"

    def __init__(self, search_reps: int = 5, seed: int = 0):
        self.search_reps, self.seed = search_reps, seed
        self.info = {}

    def fit(self, o, X=None):
        from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

        o = np.asarray(o, float)
        o = o[np.isfinite(o)]
        np.random.seed(self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = MarkovAutoregression(o, k_regimes=2, order=1, switching_ar=True, switching_variance=True)
            res = mod.fit(search_reps=self.search_reps, disp=False, maxiter=100)
        self.params = np.asarray(res.params)
        P = mod.regime_transition_matrix(self.params)[:, :, 0]         # [i, j] = P(S_t = i | S_{t-1} = j)
        self.Pt = P.T                                                  # [from, to]
        names = mod.param_names
        g = lambda n: self.params[names.index(n)]
        self.mu = np.array([g("const[0]"), g("const[1]")])
        self.phi = np.array([g("ar.L1[0]"), g("ar.L1[1]")])
        self.s2 = np.array([g("sigma2[0]"), g("sigma2[1]")])
        self.info = {"llf": float(res.llf), "bic": float(res.bic), "params": dict(zip(names, map(float, self.params))),
                     "durations": (1.0 / np.maximum(1 - np.diag(self.Pt), 1e-9)).tolist(),
                     "converged": bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True}
        return self

    def predict(self, o, X=None):
        """Own Hamilton filter on the joint (S_t, S_{t-1}) with the frozen parameters (NaN rows carry forward)."""
        o = np.asarray(o, float)
        T = len(o)
        Pt, mu, phi, sd = self.Pt, self.mu, self.phi, np.sqrt(self.s2)
        st = np.linalg.matrix_power(Pt.T, 200)[:, 0]
        joint = st[:, None] * Pt                                      # Pr(S_{t-1}=i, S_t=j)
        W = np.full((T, 4), np.nan)
        M = np.full((T, 4), np.nan)
        S = np.full((T, 4), np.nan)
        filt = np.full((T, 2), np.nan)
        prev = np.nan
        marg = st.copy()
        for t in range(T):
            y = o[t]
            if np.isfinite(y) and np.isfinite(prev):
                # p(y_t | S_t=j, S_{t-1}=i)
                mean = mu[None, :] + phi[None, :] * (prev - mu[:, None])
                lik = stats.norm.pdf(y, mean, sd[None, :])
                pre = marg[:, None] * Pt
                post = pre * lik
                s = post.sum()
                marg = post.sum(0) / s if s > 0 else pre.sum(0)
            else:
                marg = marg @ Pt if t > 0 else marg
            filt[t] = marg
            if np.isfinite(y):
                # predictive of y_{t+1}: components (S_t=i, S_{t+1}=j)
                w = (marg[:, None] * Pt).ravel()
                mm = (mu[None, :] + phi[None, :] * (y - mu[:, None])).ravel()
                W[t], M[t], S[t] = w, mm, np.tile(sd, 2)
            prev = y if np.isfinite(y) else prev
        mix = Mixture(np.nan_to_num(W, nan=0.25), np.nan_to_num(M), np.nan_to_num(S, nan=1.0), np.full((T, 4), np.inf))
        return mix, {"drift": mix.mean(), "filt": filt}


class TVTPMS:
    """2-regime Markov-switching mean/variance (Gaussian) with time-varying transition probabilities:
    logit P(S_{t+1}=j | S_t=i) linear in a covariate x_t (known at t). statsmodels MarkovRegression(exog_tvtp)."""

    name = "tvtp"

    def __init__(self, search_reps: int = 5, seed: int = 0):
        self.search_reps, self.seed = search_reps, seed
        self.info = {}

    def _design(self, x):
        x = np.asarray(x, float).ravel()
        return np.c_[np.ones_like(x), np.nan_to_num(x)]

    def fit(self, o, X):
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

        o = np.asarray(o, float)
        ok = np.isfinite(o)
        Z = self._design(X)
        # transition into t uses exog_tvtp[t]; we pass x_{t-1} at row t (known before o_t).
        Zl = np.vstack([Z[:1], Z[:-1]])
        np.random.seed(self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = MarkovRegression(o[ok], k_regimes=2, trend="c", switching_variance=True, exog_tvtp=Zl[ok])
            res = mod.fit(search_reps=self.search_reps, disp=False, maxiter=100)
        self.params = np.asarray(res.params)
        names = mod.param_names
        g = lambda n: self.params[names.index(n)]
        self.mu = np.array([g("const[0]"), g("const[1]")])
        self.s2 = np.array([g("sigma2[0]"), g("sigma2[1]")])
        # statsmodels tvtp params: p[0->0].tvtp0/1 (logit of P(S_t=0|S_{t-1}=0)), p[1->0].tvtp0/1
        self.b00 = np.array([g("p[0->0].tvtp0"), g("p[0->0].tvtp1")])
        self.b10 = np.array([g("p[1->0].tvtp0"), g("p[1->0].tvtp1")])
        self.info = {"llf": float(res.llf), "bic": float(res.bic), "params": dict(zip(names, map(float, self.params))),
                     "converged": bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True}
        return self

    def _P(self, z):
        p00 = special.expit(z @ self.b00)
        p10 = special.expit(z @ self.b10)
        return np.array([[p00, 1 - p00], [p10, 1 - p10]])           # [from, to]

    def predict(self, o, X):
        o = np.asarray(o, float)
        Z = self._design(X)
        T = len(o)
        sd = np.sqrt(self.s2)
        marg = np.array([0.5, 0.5])
        W = np.full((T, 2), 0.5)
        filt = np.full((T, 2), np.nan)
        for t in range(T):
            if t > 0:
                marg = marg @ self._P(Z[t - 1])                    # transition into t uses x_{t-1}
            y = o[t]
            if np.isfinite(y):
                post = marg * stats.norm.pdf(y, self.mu, sd)
                s = post.sum()
                marg = post / s if s > 0 else marg
            filt[t] = marg
            W[t] = marg @ self._P(Z[t])                            # into t+1 uses x_t (known at t)
        mix = Mixture(W, np.broadcast_to(self.mu, (T, 2)), np.broadcast_to(sd, (T, 2)), np.full((T, 2), np.inf))
        return mix, {"drift": mix.mean(), "filt": filt}
