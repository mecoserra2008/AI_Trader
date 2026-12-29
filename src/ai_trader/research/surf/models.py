"""SURF forecast models of the h-day log return (h = 1 or 7) at 08:00 UTC origins.

All free parameters are fitted on the 'fit' origins (outcome window ending <= 2024-01-01) and frozen:
  HAR-t   log-HAR of the h-day realised variance (sum of squared 1h returns): ln RV_h = b0 + b1 ln RV_d + b2 ln RV_w +
          b3 ln RV_m (OLS), sigma2 = exp(fit + s_e^2 / 2); density r = sqrt(c sigma2) T_nu (unit-variance t), mean 0;
          (c, nu) by maximum likelihood.
  GARCH-t GARCH(1,1)-t, zero mean, on the 08:00 -> 08:00 daily log returns of the origin sequence (arch, MLE); h-day
          variance = sum of the 1..h step-ahead variances; density as HAR-t with its own (c, nu).
  RND*    the 7d risk-neutral density of u = ln(S_T / F) (density.rnd_batch), shifted and scaled:
          r = l_h + m_Q h/7 + a (u - m_Q), l_h = basis_ann_30 h / 365, m_Q = E_Q[u], a = sqrt(kappa_h h / 7);
          kappa_h by maximum likelihood (one variance factor per asset and horizon).
  MIX     0.5 RND* + 0.5 HAR-t (linear pool), no free parameter.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import optimize
from scipy import stats as sst

from ai_trader.research.surf import density as dn
from ai_trader.research.surf import scoring as sc


# ------------------------------------------------------------------------------------------------------------ HAR-t
def har_design(df: dict) -> np.ndarray:
    return np.column_stack([np.ones(len(df["rv_d"])), np.log(df["rv_d"]), np.log(df["rv_w"]), np.log(df["rv_m"])])


def fit_ct(z_sd: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """ML (c, nu) for r = sqrt(c) sd T_nu (unit-variance t), given the model sd per origin."""
    ok = np.isfinite(z_sd) & np.isfinite(r) & (z_sd > 0)
    s, y = z_sd[ok], r[ok]

    def nll(p):
        c, nu = math.exp(p[0]), 2.05 + math.exp(p[1])
        sd = s * math.sqrt(c)
        return -float((sc.t_unit_logpdf(y / sd, nu) - np.log(sd)).sum())

    best = None
    for nu0 in (3.0, 5.0, 10.0):
        res = optimize.minimize(nll, [0.0, math.log(nu0 - 2.05)], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    return math.exp(best.x[0]), 2.05 + math.exp(best.x[1])


class HarT:
    def __init__(self, h: int):
        self.h = h

    def fit(self, d: dict, m: np.ndarray) -> HarT:
        X, y = har_design(d), np.log(d[f"rv_{self.h}d"])
        ok = m & np.isfinite(X).all(axis=1) & np.isfinite(y)
        self.beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        e = y[ok] - X[ok] @ self.beta
        self.s2 = float(e @ e / (ok.sum() - X.shape[1]))
        self.c, self.nu = fit_ct(self.sd_raw(d), np.where(ok, d[f"r_{self.h}d"], np.nan))
        return self

    def sd_raw(self, d: dict) -> np.ndarray:
        return np.sqrt(np.exp(har_design(d) @ self.beta + 0.5 * self.s2))

    def sd(self, d: dict) -> np.ndarray:
        return self.sd_raw(d) * math.sqrt(self.c)

    def params(self) -> dict:
        return {"beta": [float(x) for x in self.beta], "s2": self.s2, "c": self.c, "nu": self.nu}


# ---------------------------------------------------------------------------------------------------------- GARCH-t
class GarchT:
    def __init__(self, h: int):
        self.h = h

    def fit(self, d: dict, m_days: np.ndarray, m_fit: np.ndarray) -> GarchT:
        from arch import arch_model

        R = np.asarray(d["ret_d_past"], float) * 100.0
        R = np.where(np.isfinite(R), R, 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(R[m_days], mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        self.omega, self.alpha, self.beta_ = (float(res.params[k]) for k in ("omega", "alpha[1]", "beta[1]"))
        self.nu_daily = float(res.params["nu"])
        pers = self.alpha + self.beta_
        # filter over the whole origin sequence with frozen parameters. Initial variance: the mean square of the first 75
        # fit-window returns (arch's backcast length). FIX 2026-12-29 (before any verdict use of GARCH-t): the first version
        # started at omega / (1 - alpha - beta), which explodes when the fit is integrated (BTC: alpha + beta = 1.0000) and
        # inflated the BTC variances for about a year.
        s2 = np.empty(len(R))
        s2[0] = float(np.mean(R[m_days][:75] ** 2))
        for t in range(1, len(R)):
            s2[t] = self.omega + self.alpha * R[t - 1] ** 2 + self.beta_ * s2[t - 1]
        nxt = self.omega + self.alpha * R ** 2 + self.beta_ * s2          # variance of the next daily return
        # h-day variance: sum_{k<h} [pers^k nxt + omega sum_{j<k} pers^j] (no division by 1 - pers)
        pk = pers ** np.arange(self.h)
        geo = np.concatenate([[0.0], np.cumsum(pk)[:-1]])
        Vh = nxt * float(pk.sum()) + self.omega * float(geo.sum())
        self.vbar = self.omega / (1 - pers) if pers < 1 else float("inf")
        self._sd = np.sqrt(np.maximum(Vh, 1e-12)) / 100.0
        self._sd[~np.isfinite(np.asarray(d["ret_d_past"], float))] = np.nan
        self.c, self.nu = fit_ct(self._sd, np.where(m_fit, d[f"r_{self.h}d"], np.nan))
        return self

    def sd(self, d: dict) -> np.ndarray:
        return self._sd * math.sqrt(self.c)

    def params(self) -> dict:
        return {"omega": self.omega, "alpha": self.alpha, "beta": self.beta_, "nu_daily": self.nu_daily, "c": self.c, "nu": self.nu}


# ------------------------------------------------------------------------------------------------------------- RND*
class Rnd:
    def __init__(self, h: int, F: np.ndarray, diag: dict, basis: np.ndarray):
        self.h, self.F, self.diag = h, F, diag
        self.C = dn.cdf_v(np.where(np.isfinite(F), F, 0.0) + 0.0)
        self.C[~np.isfinite(F).all(axis=1)] = np.nan
        self.basis = np.where(np.isfinite(basis), basis, 0.0)
        self.kappa = 1.0

    def loc(self) -> np.ndarray:
        return self.basis * self.h / 365.0 + self.diag["mean_u"] * self.h / 7.0

    def a(self, kappa: float | None = None) -> float:
        return math.sqrt((self.kappa if kappa is None else kappa) * self.h / 7.0)

    def v_of(self, r: np.ndarray, kappa: float | None = None) -> np.ndarray:
        return (self.diag["mean_u"] + (r - self.loc()) / self.a(kappa)) / self.diag["s"]

    def logpdf(self, r: np.ndarray, kappa: float | None = None) -> np.ndarray:
        f = dn.interp_rows(self.F, self.v_of(r, kappa))
        with np.errstate(divide="ignore"):
            lf = np.log(np.where(np.isfinite(f), f, 0.0)) - np.log(self.diag["s"]) - math.log(self.a(kappa))
        lf[~np.isfinite(self.diag["s"])] = np.nan
        return lf

    def cdf(self, r: np.ndarray) -> np.ndarray:
        v = self.v_of(r)
        c = dn.interp_rows(self.C, np.clip(v, dn.V[0], dn.V[-1] - 1e-9))
        return np.where(np.isfinite(self.diag["s"]), c, np.nan)

    def fit(self, r: np.ndarray, m: np.ndarray) -> Rnd:
        ok = m & np.isfinite(r) & np.isfinite(self.diag["s"])

        def nll(lk):
            return -float(sc.floor_log(self.logpdf(r, math.exp(lk))[ok]).sum())

        grid = np.linspace(math.log(0.1), math.log(4.0), 60)
        vals = [nll(g) for g in grid]
        g0 = grid[int(np.argmin(vals))]
        res = optimize.minimize_scalar(nll, bounds=(g0 - 0.1, g0 + 0.1), method="bounded", options={"xatol": 1e-6})
        self.kappa = math.exp(res.x)
        return self

    def sd(self) -> np.ndarray:
        """sd of the rescaled density (s sd_v a)."""
        Vm = (dn.V[None, :] * np.nan_to_num(self.F)).sum(axis=1) * dn.DV
        var_v = ((dn.V[None, :] - Vm[:, None]) ** 2 * np.nan_to_num(self.F)).sum(axis=1) * dn.DV
        return self.diag["s"] * np.sqrt(var_v) * self.a()


# ------------------------------------------------------------------------------------------------- common evaluation
def t_logpdf(r, sd, nu):
    return sc.t_unit_logpdf(r / sd, nu) - np.log(sd)


def t_cdf(r, sd, nu):
    return sc.t_unit_cdf(r / sd, nu)


def quantile_grid(cdf_rows: np.ndarray, grid: np.ndarray, alpha: float) -> np.ndarray:
    """Per-row inverse CDF by linear interpolation on a monotone grid."""
    out = np.full(cdf_rows.shape[0], np.nan)
    for i in range(cdf_rows.shape[0]):
        c = cdf_rows[i]
        if np.isfinite(c).all():
            cc = np.maximum.accumulate(c)
            out[i] = float(np.interp(alpha, cc, grid[i]))
    return out


def rgrid(sd_max: np.ndarray, m: int = 2001, k: float = 14.0) -> np.ndarray:
    return np.linspace(-k, k, m)[None, :] * sd_max[:, None]


def touch_prob(cdf_at: callable, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reflection approximation: P(max >= b) ~ min(1, 2 (1 - G(b))), P(min <= -b) ~ min(1, 2 G(-b))."""
    up = np.minimum(1.0, 2.0 * (1.0 - cdf_at(b)))
    dn_ = np.minimum(1.0, 2.0 * cdf_at(-b))
    return up, dn_


def norm_ppf(p):
    return sst.norm.ppf(p)
