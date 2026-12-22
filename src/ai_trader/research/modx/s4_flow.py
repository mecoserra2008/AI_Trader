"""MODX stage 4, part 1: the hidden reflexivity variable (registered: research/hypotheses.yaml block MODX stage 4,
H-MODX-41..57; design in research/hypotheses_pending/MODX_S4.yaml).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --name modx_s4 -- \
        .venv/Scripts/python.exe -m ai_trader.research.modx.s4_flow build            # 15m flow series (8 symbols)
        .venv/Scripts/python.exe -m ai_trader.research.modx.s4_flow fit <SYM>        # flow-state fits, one symbol / process

Flow: Binance USDT-M 1m klines (data/research/relx/binance_klines_1m) -> per 15m bar x = (2 buy_q - quote_vol) / quote_vol.
Deseasonalised per fold: x~ = (x - m_how) / s_how (hour-of-week mean / sd of the fold's training window).
Flow-state variants (per symbol, per fold, on the last 180 days = 17,280 bars of x~ before the fold's test start; filtered
forward with frozen parameters; filtered quantities only):
  F-a1 MSAR-t   2-state MS-AR(1), Student-t errors (nu per state, floor 3), ECM, 8 random starts
  F-a2 MSAR-g   the same, Gaussian errors
  F-b  KIM      latent switching AR(1) signal + noise, Kim (1994) filter, lockstep BFGS from the best 3 of 32 starts
  F-c1 TVAR-mle random-walk (c_t, phi_t), Gaussian, statsmodels MLE
  F-c2 TVAR-fix the same, state variances fixed at 1e-4 var(x~)
  baseline AR-t constant AR(1) with Student-t errors (same ECM with K = 1)
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
import traceback
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H

OUT = D.OUT / "s4"
FLOW = OUT / "flow15"
FITS = OUT / "flowfits"
RELX = D.ROOT / "data" / "research" / "relx" / "binance_klines_1m"
BAR_MS = 900_000
WIN = 17_280                     # 180 days of 15m bars
SEED = 20261222
LOG2PI = math.log(2 * math.pi)
FOLD_STARTS = [("wf0", datetime(2022, 1, 1, tzinfo=UTC)), ("wf1", datetime(2023, 1, 1, tzinfo=UTC)),
               ("wf2", datetime(2024, 1, 1, tzinfo=UTC)), ("wf3", datetime(2025, 1, 1, tzinfo=UTC)),
               ("wf4", datetime(2026, 1, 1, tzinfo=UTC)), ("holdout", datetime(2026, 7, 1, tzinfo=UTC))]
VARIANTS = ("F-a1", "F-a2", "F-b", "F-c1", "F-c2")
assert not set(D.CRYPTO) & D.FORBIDDEN


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


# ====================================================================================================== flow series
def build_flow(sym: str) -> pl.DataFrame:
    fs = sorted((RELX / sym).glob("*.parquet"))
    parts = []
    for f in fs:
        d = pl.read_parquet(f, columns=["ts", "quote_vol", "buy_q"])
        parts.append(d.with_columns((pl.col("ts") // BAR_MS * BAR_MS).alias("bar_ms"))
                     .group_by("bar_ms").agg(pl.col("quote_vol").cast(pl.Float64).sum().alias("qv"),
                                             pl.col("buy_q").cast(pl.Float64).sum().alias("bq"), pl.len().alias("n")))
        del d
    g = pl.concat(parts).group_by("bar_ms").agg(pl.col("qv").sum(), pl.col("bq").sum(), pl.col("n").sum()).sort("bar_ms")
    t0, t1 = int(g["bar_ms"][0]), int(g["bar_ms"][-1])
    grid = pl.DataFrame({"bar_ms": np.arange(t0, t1 + BAR_MS, BAR_MS, dtype=np.int64)})
    g = grid.join(g, on="bar_ms", how="left")
    x = np.where(g["qv"].fill_null(0).to_numpy() > 0, (2 * g["bq"].fill_null(0).to_numpy() - g["qv"].fill_null(0).to_numpy())
                 / np.maximum(g["qv"].fill_null(0).to_numpy(), 1e-12), np.nan)
    x[(g["n"].fill_null(0).to_numpy() < 10)] = np.nan          # fewer than 10 of 15 minutes present -> missing
    return g.with_columns(pl.Series("x", x)).select("bar_ms", "x", "qv", "n")


def how(bar_ms: np.ndarray) -> np.ndarray:
    return ((bar_ms // 3_600_000) % 168).astype(np.int64)


def deseason(x: np.ndarray, h: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, dict]:
    m = np.zeros(168)
    s = np.ones(168)
    for k in range(168):
        v = x[train][h[train] == k]
        v = v[np.isfinite(v)]
        if len(v) >= 20:
            m[k], s[k] = v.mean(), max(v.std(), 1e-6)
    return (x - m[h]) / s[h], {"m_range": [float(m.min()), float(m.max())], "s_range": [float(s.min()), float(s.max())]}


# ====================================================================================================== MS-AR(1) (EM / ECM)
def _nu_update(gam: np.ndarray, u: np.ndarray, nu_old: float, lo: float = 3.0, hi: float = 200.0) -> float:
    """ECME update of a Student-t df (Peel & McLachlan 2000)."""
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


def _ar_logpdf(y, xl, mu, phi, sd, nu) -> np.ndarray:
    """(T, K) log density of y_t under state k: dist(mu_k + phi_k xl_t, sd_k, nu_k); NaN rows -> 0 (no information)."""
    r = (y[:, None] - mu[None] - phi[None] * xl[:, None]) / sd[None]
    g = ~np.isfinite(nu)
    lp = np.where(g[None], -0.5 * (LOG2PI + r * r), stats.t.logpdf(r, np.where(g, 30.0, nu)[None])) - np.log(sd)[None]
    lp[~np.isfinite(lp)] = 0.0
    return lp


class MSAR:
    """K-state Markov-switching AR(1) on an observed series with Gaussian (dist 'g') or Student-t (dist 't') errors,
    estimated by EM / ECM from n_starts random starts (best training log-likelihood). K = 1 gives the constant AR(1)."""

    def __init__(self, K: int = 2, dist: str = "t", n_starts: int = 8, max_iter: int = 300, tol: float = 1e-7, seed: int = SEED):
        self.K, self.dist, self.n_starts, self.max_iter, self.tol, self.seed = K, dist, n_starts, max_iter, tol, seed

    def _em(self, y, xl, rng):
        from hmmlearn import _hmmc

        K = self.K
        ok = np.isfinite(y) & np.isfinite(xl)
        yy, xx = np.where(ok, y, 0.0), np.where(ok, xl, 0.0)
        sdy = np.nanstd(y[ok])
        phi = np.sort(np.r_[rng.uniform(-0.2, 0.15), rng.uniform(0.2, 0.7, K - 1)])[:K] if K > 1 else np.array([rng.uniform(-0.1, 0.3)])
        mu = rng.normal(0, 0.05, K)
        sd = sdy * rng.uniform(0.6, 1.4, K)
        nu = np.full(K, 6.0) if self.dist == "t" else np.full(K, np.inf)
        if K > 1:
            d = rng.uniform(0.9, 0.995, K)
            A = np.full((K, K), 0.0)
            for k in range(K):
                A[k] = (1 - d[k]) / (K - 1)
                A[k, k] = d[k]
        else:
            A = np.ones((1, 1))
        pi = np.full(K, 1.0 / K)
        prev, it, llf = -np.inf, 0, -np.inf
        for it in range(self.max_iter):
            lf = _ar_logpdf(y, xl, mu, phi, sd, nu)
            llf, fwd = _hmmc.forward_log(pi, A, lf)
            if K > 1:
                bwd = _hmmc.backward_log(pi, A, lf)
                lg = fwd + bwd
                lg -= lg.max(1, keepdims=True)
                gam = np.exp(lg)
                gam /= gam.sum(1, keepdims=True)
                xi = np.exp(_hmmc.compute_log_xi_sum(fwd, A, bwd, lf))
                A = np.maximum(xi, 1e-8)
                A /= A.sum(1, keepdims=True)
                pi = np.maximum(gam[0], 1e-6)
                pi /= pi.sum()
            else:
                gam = np.ones((len(y), 1))
            gam = gam * ok[:, None]
            r = (yy[:, None] - mu[None] - phi[None] * xx[:, None]) / sd[None]
            u = (nu[None] + 1) / (nu[None] + r * r) if self.dist == "t" else np.ones_like(r)
            for k in range(K):
                w = gam[:, k] * u[:, k]
                sw, sx, sxx = w.sum(), (w * xx).sum(), (w * xx * xx).sum()
                sy, sxy = (w * yy).sum(), (w * xx * yy).sum()
                det = sw * sxx - sx * sx
                if sw > 5 and det > 1e-12:
                    mu[k] = (sxx * sy - sx * sxy) / det
                    phi[k] = float(np.clip((sw * sxy - sx * sy) / det, -0.99, 0.99))
                res = yy - mu[k] - phi[k] * xx
                sd[k] = math.sqrt(max((w * res * res).sum() / max(gam[:, k].sum(), 1e-12), 1e-8))
            if self.dist == "t":
                r = (yy[:, None] - mu[None] - phi[None] * xx[:, None]) / sd[None]
                u = (nu[None] + 1) / (nu[None] + r * r)
                nu = np.array([_nu_update(gam[:, k], u[:, k], nu[k]) for k in range(K)])
            if abs(llf - prev) < self.tol * max(1.0, abs(llf)):
                break
            prev = llf
        lf = _ar_logpdf(y, xl, mu, phi, sd, nu)
        llf, _ = _hmmc.forward_log(pi, A, lf)
        return {"llf": float(llf), "mu": mu.copy(), "phi": phi.copy(), "sd": sd.copy(), "nu": nu.copy(), "A": A.copy(),
                "pi": pi.copy(), "iters": it + 1, "converged": it + 1 < self.max_iter}

    def fit(self, y: np.ndarray):
        y = np.asarray(y, float)
        xl = np.r_[np.nan, y[:-1]]
        rng = np.random.default_rng(self.seed)
        runs = []
        for _ in range(self.n_starts if self.K > 1 else 1):
            try:
                runs.append(self._em(y, xl, rng))
            except MemoryError:
                raise
            except Exception as e:  # noqa: BLE001  (a failed start is logged, the other starts continue)
                runs.append({"llf": -np.inf, "error": f"{type(e).__name__}: {e}"})
        lls = np.array([r["llf"] for r in runs])
        b = runs[int(np.argmax(lls))]
        o = np.argsort(b["phi"])                                    # state K-1 = the most persistent (highest phi)
        self.mu, self.phi, self.sd, self.nu = b["mu"][o], b["phi"][o], b["sd"][o], b["nu"][o]
        self.A, self.pi = b["A"][np.ix_(o, o)], b["pi"][o]
        fin = lls[np.isfinite(lls)]
        self.info = {"llf": b["llf"], "start_llfs": [float(v) for v in lls], "restart_gain_first": float(fin.max() - lls[0]) if np.isfinite(lls[0]) else None,
                     "restart_spread": float(fin.max() - fin.min()) if len(fin) else None, "converged": bool(b["converged"]),
                     "iters": int(b["iters"]), "mu": self.mu.tolist(), "phi": self.phi.tolist(), "sd": self.sd.tolist(),
                     "nu": [float(v) for v in self.nu], "durations": (1.0 / np.maximum(1 - np.diag(self.A), 1e-9)).tolist(),
                     "nu_at_floor": bool(self.dist == "t" and np.any(self.nu <= 3.0 + 1e-6))}
        return self

    def run(self, y: np.ndarray) -> tuple[np.ndarray, H.Mixture]:
        """Filtered P(S_t | y_<=t) (T, K) and the one-step predictive of y_t made at t-1 (row t)."""
        from hmmlearn import _hmmc

        y = np.asarray(y, float)
        xl = np.r_[np.nan, y[:-1]]
        lf = _ar_logpdf(y, xl, self.mu, self.phi, self.sd, self.nu)
        _, fwd = _hmmc.forward_log(self.pi, self.A, lf)
        fwd -= fwd.max(1, keepdims=True)
        filt = np.exp(fwd)
        filt /= filt.sum(1, keepdims=True)
        T, K = len(y), self.K
        w = np.vstack([self.pi[None], filt[:-1] @ self.A])
        m = self.mu[None] + self.phi[None] * np.nan_to_num(xl)[:, None]
        mix = H.Mixture(w, m, np.broadcast_to(self.sd, (T, K)), np.broadcast_to(self.nu, (T, K)))
        return filt, mix


# ====================================================================================================== Kim latent switching AR(1)
def kim_ar_filter(theta: np.ndarray, y: np.ndarray, keep: bool = False):
    """Vectorised Kim (1994) filter for a POPULATION of parameter vectors.

    theta (N, 8) = [c, atanh(phi0 / .99), atanh(phi1 / .99), log R, log Q0, log Q1, logit p00, logit p11].
    y_t = c + f_t + e_t, e ~ N(0, R); f_t = phi_{S_t} f_{t-1} + eta_t, eta ~ N(0, Q_{S_t}); S Markov.
    Returns loglik (N,), and if keep (member 0): filtered P(S_t) (T, 2) and the one-step predictive mixture of y_t made at
    t-1 (weights / means / vars (T, 4) over (i, j))."""
    theta = np.atleast_2d(theta)
    N = theta.shape[0]
    T = len(y)
    c = theta[:, 0]
    phi = 0.99 * np.tanh(theta[:, 1:3])                      # (N, j)
    R = np.exp(theta[:, 3])
    Q = np.exp(theta[:, 4:6])
    p00, p11 = special.expit(theta[:, 6]), special.expit(theta[:, 7])
    Pi = np.stack([np.stack([p00, 1 - p00], 1), np.stack([1 - p11, p11], 1)], 1)   # (N, i, j)
    st = (1 - p11) / np.maximum(2 - p00 - p11, 1e-12)
    pr = np.stack([st, 1 - st], 1)
    a = np.zeros((N, 2))
    P = Q / np.maximum(1 - phi**2, 1e-3)
    ll = np.zeros(N)
    if keep:
        F_ = np.full((T, 2), np.nan)
        W = np.full((T, 4), np.nan)
        M = np.full((T, 4), np.nan)
        V = np.full((T, 4), np.nan)
    phi_j = phi[:, None, :]
    Q_j = Q[:, None, :]
    for t in range(T):
        pre = pr[:, :, None] * Pi
        aij = a[:, :, None] * phi_j                            # (N, i, j)
        Pij = P[:, :, None] * phi_j * phi_j + Q_j
        Fij = Pij + R[:, None, None]
        if keep:
            W[t] = pre[0].ravel()
            M[t] = (c[0] + aij[0]).ravel()
            V[t] = Fij[0].ravel()
        yt = y[t]
        if math.isfinite(yt):
            v = yt - c[:, None, None] - aij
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
        prj = post.sum(axis=1)
        wgt = post / np.maximum(prj[:, None, :], 1e-300)
        a = (wgt * au).sum(axis=1)
        P = (wgt * (Pu + (au - a[:, None, :]) ** 2)).sum(axis=1)
        pr = prj
        if keep:
            F_[t] = pr[0]
    if keep:
        return ll, (F_, W, M, V)
    return ll


class KimAR:
    name = "kim_ar"

    def __init__(self, n_screen: int = 32, n_starts: int = 3, maxiter: int = 40, seed: int = SEED):
        self.n_screen, self.n_starts, self.maxiter, self.seed = n_screen, n_starts, maxiter, seed

    def fit(self, y: np.ndarray):
        y = np.asarray(y, float)
        v = float(np.nanvar(y))
        lv = math.log(v)
        rng = np.random.default_rng(self.seed)
        n = self.n_screen
        pop = np.c_[rng.normal(0, 0.02, n), np.arctanh(rng.uniform(-0.3, 0.3, n) / 0.99), np.arctanh(rng.uniform(0.4, 0.95, n) / 0.99),
                    lv + rng.uniform(-0.5, 0.0, n), lv + rng.uniform(-6, -2, n), lv + rng.uniform(-6, -2, n),
                    rng.uniform(2.0, 5.0, n), rng.uniform(2.0, 5.0, n)]
        f0 = kim_ar_filter(pop, y)
        starts = pop[np.argsort(-np.where(np.isfinite(f0), f0, -np.inf))[: self.n_starts]]
        best, lls = self._bfgs(starts, y)
        k = int(np.argmax(lls))
        th = best[k].copy()
        if 0.99 * math.tanh(th[1]) > 0.99 * math.tanh(th[2]):     # order: regime 1 = higher phi (persistent)
            th = th[[0, 2, 1, 3, 5, 4, 7, 6]]
        self.theta = th
        phi = 0.99 * np.tanh(th[1:3])
        p = special.expit(th[6:8])
        self.info = {"llf": float(lls[k]), "start_llfs": [float(x) for x in lls], "restart_gain_first": float(lls.max() - lls[0]),
                     "restart_spread": float(lls.max() - lls.min()), "screen_best": float(np.nanmax(f0)),
                     "phi": phi.tolist(), "R": float(math.exp(th[3])), "Q": np.exp(th[4:6]).tolist(), "p00": float(p[0]),
                     "p11": float(p[1]), "durations": (1.0 / np.maximum(1 - p, 1e-9)).tolist(), "c": float(th[0])}
        return self

    def _bfgs(self, starts: np.ndarray, y: np.ndarray):
        S, d = starts.shape
        h = 1e-4
        x = starts.copy()
        alphas = np.array([1.0, 0.3, 0.1, 0.03, 0.01, 1e-3])
        E = np.eye(d)

        def f_and_g(xs):
            pts = [xs] + [xs + h * E[i] for i in range(d)] + [xs - h * E[i] for i in range(d)]
            ll = kim_ar_filter(np.concatenate(pts), y).reshape(2 * d + 1, S)
            return -ll[0], -(ll[1:d + 1] - ll[d + 1:]).T / (2 * h)

        f, g = f_and_g(x)
        H0 = lambda gs: np.eye(d) / max(np.linalg.norm(gs), 1.0)  # noqa: E731
        Hs = np.stack([H0(g[s]) for s in range(S)])
        active = np.ones(S, bool)
        for _ in range(self.maxiter):
            p = -np.einsum("sij,sj->si", Hs, g)
            cand = np.concatenate([x + a * p for a in alphas])
            fc = -kim_ar_filter(cand, y).reshape(len(alphas), S)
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
                    if np.allclose(Hs[s], H0(g[s])):
                        active[s] = False
                    Hs[s] = H0(g[s])
                    continue
                sv, yv = xn[s] - x[s], gn[s] - g[s]
                sy = sv @ yv
                if sy > 1e-10:
                    rho = 1.0 / sy
                    I = np.eye(d)
                    Hs[s] = (I - rho * np.outer(sv, yv)) @ Hs[s] @ (I - rho * np.outer(yv, sv)) + rho * np.outer(sv, sv)
            x, f, g = xn, fn, gn
        return x, -f

    def run(self, y: np.ndarray) -> tuple[np.ndarray, H.Mixture]:
        _, (F_, W, M, V) = kim_ar_filter(self.theta[None], np.asarray(y, float), keep=True)
        return F_, H.Mixture(W, M, np.sqrt(V), np.full_like(W, np.inf))


# ====================================================================================================== TV-AR(1) Kalman
def _tvreg():
    from statsmodels.tsa.statespace.mlemodel import MLEModel

    class TVAR(MLEModel):
        """y_t = c_t + phi_t y_{t-1} + e_t; (c_t, phi_t) random walks with diagonal W."""

        def __init__(self, y):
            y = np.asarray(y, float)
            xl = np.r_[np.nan, y[:-1]]
            endog = y.copy()
            bad = ~np.isfinite(xl)
            endog[bad] = np.nan
            X = np.c_[np.ones(len(y)), np.where(np.isfinite(xl), xl, 0.0)]
            super().__init__(endog, k_states=2, initialization="known", initial_state=np.zeros(2), initial_state_cov=np.eye(2) * 0.1)
            self["design"] = X.T[None, :, :]
            self["transition"] = np.eye(2)
            self["selection"] = np.eye(2)
            self._v = float(np.nanvar(y))

        @property
        def param_names(self):
            return ["sigma2.e", "sigma2.c", "sigma2.phi"]

        @property
        def start_params(self):
            return np.r_[self._v, 1e-5 * self._v, 1e-4 * self._v]

        def transform_params(self, u):
            return np.asarray(u) ** 2

        def untransform_params(self, c):
            return np.sqrt(np.abs(c))

        def update(self, params, **kw):
            params = super().update(params, **kw)
            self["obs_cov", 0, 0] = params[0]
            self["state_cov"] = np.diag(params[1:])

    return TVAR


class TVAR:
    name = "tvar"

    def __init__(self, est: str = "mle", q: float = 1e-4):
        self.est, self.q = est, q

    def fit(self, y: np.ndarray):
        mod = _tvreg()(y)
        v = mod._v
        if self.est == "fixed":
            self.params = np.r_[v, self.q * v, self.q * v]
            self.info = {"fixed": True, "params": self.params.tolist()}
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = mod.fit(disp=False, method="lbfgs", maxiter=200)
            self.params = np.asarray(res.params)
            self.info = {"converged": bool(res.mle_retvals.get("converged", True)), "llf": float(res.llf), "params": self.params.tolist(),
                         "boundary_phi": bool(self.params[2] < 1e-8), "boundary_c": bool(self.params[1] < 1e-8 * max(v, 1e-12))}
        return self

    def run(self, y: np.ndarray) -> tuple[np.ndarray, H.Mixture]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = _tvreg()(y).filter(self.params)
        phi = np.asarray(r.filtered_state[1])
        m = np.asarray(r.forecasts[0])
        v = np.asarray(r.forecasts_error_cov[0, 0])
        return phi, H.gaussian(np.nan_to_num(m), np.nan_to_num(v, nan=1.0))


# ====================================================================================================== fold runner
def make(vid: str):
    return {"F-a1": lambda: MSAR(2, "t"), "F-a2": lambda: MSAR(2, "g"), "F-b": lambda: KimAR(),
            "F-c1": lambda: TVAR("mle"), "F-c2": lambda: TVAR("fixed", 1e-4), "AR-t": lambda: MSAR(1, "t")}[vid]()


def _j(o):
    if isinstance(o, dict):
        return {k: _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, np.ndarray):
        return _j(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def fit_symbol(sym: str, variants: tuple[str, ...] = VARIANTS + ("AR-t",)) -> None:
    FITS.mkdir(parents=True, exist_ok=True)
    f = pl.read_parquet(FLOW / f"{sym}.parquet")
    bar = f["bar_ms"].to_numpy()
    x = f["x"].to_numpy()
    h = how(bar)
    end_ms = int(bar[-1]) + BAR_MS
    out_rows, info = [], {"symbol": sym, "folds": []}
    for fi, (fname, fstart) in enumerate(FOLD_STARTS):
        s_ms = ms(fstart)
        e_ms = ms(FOLD_STARTS[fi + 1][1]) if fi + 1 < len(FOLD_STARTS) else end_ms
        i0 = int(np.searchsorted(bar, s_ms))
        tr = np.arange(max(0, i0 - WIN), i0)
        if len(tr) < WIN // 2 or np.isfinite(x[tr]).sum() < WIN // 3:
            info["folds"].append({"fold": fname, "skipped": "insufficient training bars", "n_train": int(len(tr))})
            continue
        # output rows: fold's test block (wf0 also its training window, for training-only use of 2021 events)
        lo = tr[0]
        hi = int(np.searchsorted(bar, e_ms))
        xt, dsi = deseason(x, h, tr)
        y = xt[lo:hi]
        ntr = len(tr)
        card = H.series_checks(y[:ntr])
        rec = {"fold": fname, "train_start": int(bar[tr[0]]), "test_start": s_ms, "test_end": e_ms, "n_train": int(ntr),
               "deseason": dsi, "card": card, "models": {}}
        cols = {"bar_ms": bar[lo:hi], "fold": np.full(hi - lo, fname), "in_fit": np.arange(lo, hi) < i0, "xt": y.astype(np.float32)}
        for vid in variants:
            t0 = time.time()
            try:
                m = make(vid).fit(y[:ntr])
                st, mix = m.run(y)
                ls = mix.logpdf(np.nan_to_num(y))
                ls[~np.isfinite(y)] = np.nan
                ls[0] = np.nan
                res_chk = H.residual_checks(mix.take(np.arange(ntr, len(y))), y[ntr:]) if len(y) > ntr + 30 else {}
                if vid in ("F-c1", "F-c2"):
                    thr = float(np.nanpercentile(st[:ntr][ntr // 10:], 67))        # skip the first 10 % (initial transient)
                    cols[f"{vid}_p"] = st.astype(np.float32)
                    cols[f"{vid}_pers"] = (st > thr)
                    extra = {"phi_thr67": thr, "phi_q": np.nanpercentile(st[ntr:], [5, 50, 95]).tolist() if len(y) > ntr else None}
                elif vid == "AR-t":
                    extra = {}
                else:
                    cols[f"{vid}_p"] = st[:, -1].astype(np.float32)
                    cols[f"{vid}_pers"] = st[:, -1] > 0.5
                    extra = {"share_pers_test": float(np.mean(st[ntr:, -1] > 0.5)) if len(y) > ntr else None}
                cols[f"{vid}_ls"] = ls.astype(np.float32)
                rec["models"][vid] = {"secs": round(time.time() - t0, 1), **_j(m.info), **_j(extra), "pit": _j(res_chk)}
                del m, mix, st
            except MemoryError:
                raise                                   # RAM cap: abort, never a model failure
            except Exception as e:                      # noqa: BLE001  (failed fit is a result)
                rec["models"][vid] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}
            gc.collect()
            print(f"  {sym} {fname} {vid}: {rec['models'][vid].get('secs', 'ERR')}s", flush=True)
        info["folds"].append(rec)
        out_rows.append(pl.DataFrame(cols))
    pl.concat(out_rows, how="diagonal_relaxed").write_parquet(FITS / f"{sym}.parquet")
    (FITS / f"{sym}.json").write_text(json.dumps(_j(info), indent=1), encoding="utf-8")


def build_all() -> None:
    FLOW.mkdir(parents=True, exist_ok=True)
    for sym in D.CRYPTO:
        p = FLOW / f"{sym}.parquet"
        if p.exists():
            continue
        t0 = time.time()
        g = build_flow(sym)
        g.write_parquet(p)
        print(sym, g.height, f"{time.time() - t0:.0f}s", datetime.fromtimestamp(int(g["bar_ms"][0]) / 1000, UTC).date(),
              datetime.fromtimestamp(int(g["bar_ms"][-1]) / 1000, UTC).date(), f"missing {np.isnan(g['x'].to_numpy()).mean():.4f}", flush=True)
        del g
        gc.collect()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["build"]:
        build_all()
    elif a[:1] == ["fit"]:
        for s in a[1].split(","):
            if (FITS / f"{s}.parquet").exists() and "--force" not in a:
                print("skip", s)
                continue
            fit_symbol(s, tuple(a[2].split(",")) if len(a) > 2 and not a[2].startswith("--") else VARIANTS + ("AR-t",))
    else:
        print(__doc__)
