"""MODX stage-2 scale models: generic lockstep BFGS, MS-GARCH(1,1)-t (Haas-Mittnik-Paolella), GARCH(1,1)-t, and a
Student-t predictive wrapper for Gaussian Kalman models. Same interface as models.py (fit / predict -> Mixture)."""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import optimize, special

from ai_trader.research.modx.harness import Mixture


def lockstep_bfgs(fun, starts: np.ndarray, maxiter: int = 60, h: float = 1e-4):
    """Lockstep BFGS (as models.KimSwitchingLL._bfgs) maximising fun(theta (N, d)) -> loglik (N,) from several starts;
    central-difference gradients in one vectorised call, a grid of step lengths in another."""
    S, d = starts.shape
    x = starts.copy()
    alphas = np.array([1.0, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4])
    E = np.eye(d)

    def f_and_g(xs):
        pts = [xs] + [xs + h * E[i] for i in range(d)] + [xs - h * E[i] for i in range(d)]
        ll = fun(np.concatenate(pts)).reshape(2 * d + 1, S)
        ll = np.where(np.isfinite(ll), ll, -1e18)
        return -ll[0], -(ll[1:d + 1] - ll[d + 1:]).T / (2 * h)

    f, g = f_and_g(x)
    H0 = lambda gs: np.eye(d) / max(np.linalg.norm(gs), 1.0)
    H = np.stack([H0(g[s]) for s in range(S)])
    active = np.ones(S, bool)
    for _ in range(maxiter):
        p = -np.einsum("sij,sj->si", H, g)
        fc = -fun(np.concatenate([x + a * p for a in alphas])).reshape(len(alphas), S)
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
                    active[s] = False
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


def t_logpdf_var(x, var, nu):
    """log density of a Student-t(nu) with VARIANCE var (nu > 2)."""
    sc2 = var * (nu - 2) / nu
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * sc2)
            - (nu + 1) / 2 * np.log1p(x * x / (nu * sc2)))


def garch_par(th):
    """(.., 3) -> omega, alpha, beta with alpha + beta = 0.999 expit(u), alpha share expit(v)."""
    om = np.exp(th[..., 0])
    pers = 0.999 * special.expit(th[..., 1])
    sh = special.expit(th[..., 2])
    return om, pers * sh, pers * (1 - sh)


def msgarch_filter(theta: np.ndarray, y: np.ndarray, keep: bool = False, v0: float | None = None):
    """Vectorised Hamilton filter of a 2-regime MS-GARCH(1,1)-t (Haas-Mittnik-Paolella 2004) for a population of
    parameter vectors theta (N, 9) = [garch0 (3), garch1 (3), log(nu - 2), logit p00, logit p11]. Each regime's
    variance follows its own GARCH recursion driven by the observed y (no path dependence)."""
    theta = np.atleast_2d(theta)
    N = theta.shape[0]
    T = len(y)
    om0, a0, b0 = garch_par(theta[:, 0:3])
    om1, a1, b1 = garch_par(theta[:, 3:6])
    om, al, be = np.stack([om0, om1], 1), np.stack([a0, a1], 1), np.stack([b0, b1], 1)
    nu = 2.0 + np.exp(theta[:, 6])
    p00, p11 = special.expit(theta[:, 7]), special.expit(theta[:, 8])
    P = np.stack([np.stack([p00, 1 - p00], 1), np.stack([1 - p11, p11], 1)], 1)       # (N, from, to)
    if v0 is None:                      # fitting only: the variance initialisation must come from TRAINING data at predict time
        v0 = float(np.nanvar(y)) if np.isfinite(y).sum() > 2 else 1.0
    h = np.full((N, 2), v0)
    st = (1 - p11) / np.maximum(2 - p00 - p11, 1e-12)
    pr = np.stack([st, 1 - st], 1)
    ll = np.zeros(N)
    if keep:
        W = np.full((T, 2), np.nan)
        V = np.full((T, 2), np.nan)
        F_ = np.full((T, 2), np.nan)
    for t in range(T):
        yt = y[t]
        if np.isfinite(yt):
            lp = t_logpdf_var(yt, h, nu[:, None]) + np.log(np.maximum(pr, 1e-300))
            mx = lp.max(1, keepdims=True)
            e = np.exp(lp - mx)
            s = e.sum(1)
            ll += np.log(s) + mx[:, 0]
            post = e / s[:, None]
            h = om + al * yt * yt + be * h
        else:
            post = pr
        pr = np.einsum("ni,nij->nj", post, P)
        if keep:
            W[t], V[t], F_[t] = pr[0], h[0], post[0]
    if keep:
        return ll, (W, V, F_, float(nu[0]))
    return ll


class MSGARCHt:
    """2-regime MS-GARCH(1,1)-t on raw returns (x 100), MLE by lockstep BFGS from 3 of 48 screened starts."""

    name = "msgarch_t"

    def __init__(self, n_starts: int = 3, maxiter: int = 60, seed: int = 0, scale: float = 100.0):
        self.n_starts, self.maxiter, self.seed, self.scale = n_starts, maxiter, seed, scale
        self.info = {}

    def fit(self, o, X=None):
        y = np.asarray(o, float) * self.scale
        y = y[np.argmax(np.isfinite(y)):]
        v = float(np.nanvar(y))
        self.v0 = v
        rng = np.random.default_rng(self.seed)
        n = 48
        pop = np.c_[np.log(v * 0.02) + rng.uniform(-2, 0, n), rng.uniform(2, 6, n), rng.uniform(-3, -1, n),
                    np.log(v * 0.05) + rng.uniform(-1, 1, n), rng.uniform(1, 5, n), rng.uniform(-2, 0, n),
                    rng.uniform(0.0, 2.5, n), rng.uniform(2, 5, n), rng.uniform(1, 4, n)]
        f0 = msgarch_filter(pop, y)
        starts = pop[np.argsort(-np.where(np.isfinite(f0), f0, -1e18))[: self.n_starts]]
        best, lls = lockstep_bfgs(lambda th: msgarch_filter(th, y), starts, self.maxiter)
        k = int(np.argmax(lls))
        self.theta = best[k]
        om, a, b = garch_par(np.stack([self.theta[0:3], self.theta[3:6]]))
        p00, p11 = float(special.expit(self.theta[7])), float(special.expit(self.theta[8]))
        self.info = {"llf": float(lls[k]), "start_llfs": [float(x) for x in lls], "restart_spread": float(np.max(lls) - np.min(lls)),
                     "omega": om.tolist(), "alpha": a.tolist(), "beta": b.tolist(), "nu": float(2 + np.exp(self.theta[6])),
                     "p00": p00, "p11": p11, "durations": [1 / max(1 - p00, 1e-9), 1 / max(1 - p11, 1e-9)]}
        return self

    def predict(self, o, X=None):
        y = np.asarray(o, float) * self.scale
        _, (W, V, F_, nu) = msgarch_filter(self.theta[None], y, keep=True, v0=self.v0)
        sc = np.sqrt(np.maximum(V, 1e-12) * (nu - 2) / nu) / self.scale
        W = np.nan_to_num(W, nan=0.5)
        mix = Mixture(W, np.zeros_like(W), np.nan_to_num(sc, nan=1.0), np.full_like(W, nu))
        return mix, {"drift": np.zeros(len(y)), "filt": F_}


class GARCHt:
    """GARCH(1,1)-t on raw returns x 100 (arch MLE on the training rows), filtered forward with frozen parameters."""

    name = "garch_t"

    def __init__(self, scale: float = 100.0):
        self.scale = scale
        self.info = {}

    def fit(self, o, X=None):
        from arch import arch_model

        y = np.asarray(o, float) * self.scale
        y = y[np.isfinite(y)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
        pr = res.params
        self.om, self.al, self.be = float(pr["omega"]), float(pr["alpha[1]"]), float(pr["beta[1]"])
        self.nu = max(float(pr["nu"]), 2.05)
        self.v0 = float(np.var(y))
        self.info = {"llf": float(res.loglikelihood), "params": {k: float(v) for k, v in pr.items()},
                     "persistence": self.al + self.be, "converged": int(res.convergence_flag) == 0}
        return self

    def predict(self, o, X=None):
        y = np.asarray(o, float) * self.scale
        T = len(y)
        hn = np.full(T, np.nan)
        h = self.v0
        for t in range(T):
            if np.isfinite(y[t]):
                h = self.om + self.al * y[t] ** 2 + self.be * h
            hn[t] = h
        sc = np.sqrt(hn * (self.nu - 2) / self.nu) / self.scale
        mix = Mixture(np.ones((T, 1)), np.zeros((T, 1)), sc[:, None], np.full((T, 1), self.nu))
        return mix, {"drift": np.zeros(T)}


class KalmanT:
    """Student-t predictive around a Gaussian Kalman model: same mean and variance F_{t+1}; nu by MLE (floor 3) on the
    training standardised one-step innovations."""

    def __init__(self, base):
        self.base = base
        self.name = base.name + "_t"
        self.info = {}

    def fit(self, o, X=None):
        self.base.fit(o, X)
        mix, _ = self.base.predict(o, X)
        o = np.asarray(o, float)
        u = (o[1:] - mix.m[:-1, 0]) / mix.s[:-1, 0]
        u = u[np.isfinite(u)]

        def nll(lnu):
            return -float(np.sum(t_logpdf_var(u, 1.0, 3.0 + math.exp(lnu))))

        r = optimize.minimize_scalar(nll, bounds=(-6, 6), method="bounded")
        self.nu = 3.0 + math.exp(r.x)
        self.info = {**self.base.info, "nu": self.nu, "innov_var": float(np.var(u))}
        return self

    def predict(self, o, X=None):
        mix, ex = self.base.predict(o, X)
        nu = self.nu
        return Mixture(mix.w, mix.m, mix.s * math.sqrt((nu - 2) / nu), np.full_like(mix.m, nu)), ex
