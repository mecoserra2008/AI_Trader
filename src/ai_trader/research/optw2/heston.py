"""Heston and Bates (Heston + Merton log-normal jumps) option pricing by the Lewis (2001) single integral, and a daily joint
calibration across expiries (block OPTW2, section B).

X = ln(S_T / F) under the forward measure (E[e^X] = 1). Call C = F - sqrt(F K) / pi * int_0^inf Re[e^{iux} phi(u - i/2)] /
(u^2 + 1/4) du, x = ln(F / K); puts by parity. The integral is evaluated with Gauss-Legendre on u = y / s_e, y in [0, Y_MAX],
s_e = sigma_atm,e sqrt(tau_e) (the expiry's market scale), so very short tenors keep enough resolution.
Heston CF in the 'little trap' form (Albrecher et al. 2007).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

Y_MAX = 40.0
U_SPLIT = 5.0
_g1, _w1 = np.polynomial.legendre.leggauss(40)
_g2, _w2 = np.polynomial.legendre.leggauss(120)


def nodes(scale: float) -> tuple[np.ndarray, np.ndarray]:
    """u-nodes / weights: 40 Gauss-Legendre nodes on [0, 5] (the 1 / (u^2 + 1/4) peak) and 120 on [5, max(10, 40 / scale)]."""
    hi = max(10.0, Y_MAX / max(scale, 1e-4))
    u1 = 0.5 * U_SPLIT * (_g1 + 1.0)
    w1 = 0.5 * U_SPLIT * _w1
    u2 = U_SPLIT + 0.5 * (hi - U_SPLIT) * (_g2 + 1.0)
    w2 = 0.5 * (hi - U_SPLIT) * _w2
    return np.r_[u1, u2], np.r_[w1, w2]


HESTON_LB = np.array([0.0025, 0.05, 0.0025, 0.05, -0.99])
HESTON_UB = np.array([9.0, 50.0, 9.0, 15.0, 0.99])
BATES_LB = np.r_[HESTON_LB, [0.0, -0.5, 0.01]]
BATES_UB = np.r_[HESTON_UB, [20.0, 0.5, 0.5]]
NAMES = {"heston": ("v0", "kappa", "theta", "xi", "rho"), "bates": ("v0", "kappa", "theta", "xi", "rho", "lam", "muJ", "dJ")}


def cf(u: np.ndarray, tau: float, p: np.ndarray) -> np.ndarray:
    """Characteristic function of ln(S_T / F) at complex u (Heston if len(p) == 5, Bates if 8)."""
    v0, ka, th, xi, rho = p[:5]
    iu = 1j * u
    beta = ka - rho * xi * iu
    d = np.sqrt(beta * beta + xi * xi * (iu + u * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * tau)
    C = ka * th / (xi * xi) * ((beta - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (beta - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
    lg = C + D * v0
    if len(p) == 8:
        lam, mu, dj = p[5:]
        lg = lg + lam * tau * (np.exp(iu * mu - 0.5 * u * u * dj * dj) - 1.0 - iu * (math.exp(mu + 0.5 * dj * dj) - 1.0))
    return np.exp(lg)


def call_prices(F: np.ndarray, K: np.ndarray, tau: float, p: np.ndarray, scale: float) -> np.ndarray:
    """Undiscounted call prices (units of F, K) for one tau; scale = sigma_atm sqrt(tau) sets the integration range."""
    u, w = nodes(scale)
    phi = cf(u - 0.5j, tau, p)
    x = np.log(F / K)[:, None]
    ux = x * u[None, :]
    integ = (np.cos(ux) * phi.real[None, :] - np.sin(ux) * phi.imag[None, :]) / (u * u + 0.25)[None, :]
    return F - np.sqrt(F * K) / math.pi * (integ @ w)


def prices(F: np.ndarray, K: np.ndarray, tau: float, cp: np.ndarray, p: np.ndarray, scale: float) -> np.ndarray:
    c = call_prices(np.asarray(F, float), np.asarray(K, float), tau, p, scale)
    return np.where(np.asarray(cp) > 0, c, c - (F - K))


def b76(F, K, tau, sig, cp):
    from ai_trader.research.opx_surface import b76_price

    return b76_price(F, K, tau, sig, cp)


class Day:
    """One calibration snapshot: usable rows grouped by expiry key. Each market row is re-expressed as the price at the
    expiry's median tau using its own mark IV (rows of one expiry are up to 1 h apart), so a single CF per expiry suffices."""

    def __init__(self, F, K, cp, tau, iv, w, key):
        F, K, cp, tau, iv, w = (np.asarray(a, float) for a in (F, K, cp, tau, iv, w))
        key = np.asarray(key)
        self.n = len(F)
        self.groups = []
        from ai_trader.research.opx_surface import b76 as _b

        for k in np.unique(key):
            m = np.flatnonzero(key == k)
            te = float(np.median(tau[m]))
            px, _, _, vg = _b(F[m], K[m], te, iv[m], cp[m])
            atm = float(iv[m][np.argmin(np.abs(np.log(K[m] / F[m])))])
            self.groups.append({"m": m, "F": F[m], "K": K[m], "cp": cp[m], "tau": te, "px": px,
                                "vega": np.maximum(vg, 1e-6 * F[m]), "w": np.sqrt(w[m]), "scale": atm * math.sqrt(te)})

    def model(self, p: np.ndarray) -> np.ndarray:
        out = np.empty(self.n)
        for g in self.groups:
            out[g["m"]] = prices(g["F"], g["K"], g["tau"], g["cp"], p, g["scale"])
        return out

    def resid(self, p: np.ndarray, weighted: bool = True) -> np.ndarray:
        out = np.empty(self.n)
        for g in self.groups:
            mp = prices(g["F"], g["K"], g["tau"], g["cp"], p, g["scale"])
            out[g["m"]] = (mp - g["px"]) / g["vega"] * (g["w"] if weighted else 1.0)
        return np.where(np.isfinite(out), out, 10.0)


def starts(kind: str, atm2: float) -> list[np.ndarray]:
    h = [np.array([atm2, 3.0, atm2, 1.5, -0.1]), np.array([atm2, 10.0, atm2 * 0.8, 3.0, 0.1])]
    if kind == "bates":
        return [np.r_[h[0], [2.0, -0.05, 0.08]], np.r_[h[1], [5.0, 0.0, 0.15]]]
    return h


def calibrate(day: Day, kind: str, warm: np.ndarray | None, atm2: float, max_nfev: int = 200) -> tuple[np.ndarray | None, float]:
    """Least-squares fit (trf, bounds); warm start first, the fixed starts if no warm start or it fails. Returns (params,
    IS IV-RMSE proxy = rms of vega-scaled residuals without weights)."""
    lb, ub = (HESTON_LB, HESTON_UB) if kind == "heston" else (BATES_LB, BATES_UB)
    cands = ([warm] if warm is not None else []) + ([] if warm is not None else starts(kind, atm2))
    best = None
    for p0 in cands:
        p0 = np.clip(np.asarray(p0, float), lb + 1e-6, ub - 1e-6)
        try:
            r = least_squares(day.resid, p0, bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=max_nfev)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if np.all(np.isfinite(r.x)) and (best is None or r.cost < best.cost):
            best = r
    if warm is not None and (best is None or _rmse(day, best.x) > 0.03):
        for p0 in starts(kind, atm2):
            try:
                r = least_squares(day.resid, np.clip(p0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=max_nfev)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if np.all(np.isfinite(r.x)) and (best is None or r.cost < best.cost):
                best = r
    if best is None:
        return None, float("nan")
    return best.x, _rmse(day, best.x)


def _rmse(day: Day, p: np.ndarray) -> float:
    r = day.resid(p, weighted=False)
    return float(np.sqrt(np.mean(r * r)))
