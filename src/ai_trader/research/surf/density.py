"""Risk-neutral density of the 7d log return from the 08:00 deribit_svi summary (SURF, method fixed at registration).

Smile: vanna-volga (Castagna & Mercurio 2007, second-order approximation) through three pivots at tau = 7/365:
  25-delta put  sigma_P = ATM + BF - RR/2,   u_P = -z25 sigma_P sqrt(tau) + sigma_P^2 tau / 2
  ATM-forward   sigma_A = ATM,               u_A = 0
  25-delta call sigma_C = ATM + BF + RR/2,   u_C = +z25 sigma_C sqrt(tau) + sigma_C^2 tau / 2
(u = ln K/F, z25 = Phi^-1(0.75); Black-76 undiscounted deltas, the harness convention: rr25 = c25 - p25 and
bf25 = (c25 + p25)/2 - atm invert exactly to the pivot vols). The VV smile is used between the 5-delta put and 5-delta call
strikes computed with the pivot wing vols (z5 = Phi^-1(0.95)); outside, total implied variance w = sigma^2 tau is extended
linearly in u with the slope of the VV smile at the boundary, clipped to Lee's bounds ([-2, 0] left, [0, 2] right), so the
smile is C1 wherever the clip does not bind. If the VV square root is undefined the first-order VV vol is used; vols are
floored at 5 %.
Density: Breeden-Litzenberger on normalised undiscounted calls c(u) = C/F = N(d1) - e^u N(d2): f_u(u) = (c'' - c') e^-u,
central differences on the grid u = s v, v in [-12, 12] step 0.01, s = ATM sqrt(tau). Negative values are set to 0 and the
density renormalised to unit mass on the grid (negative and pre-normalisation masses are kept as diagnostics).
The function returns f_v(v) = s f_u(s v) on the common v grid so densities of many days are one (n, 2401) array.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri

TAU7 = 7.0 / 365.0
V = np.round(np.arange(-12.0, 12.0 + 1e-9, 0.01), 10)
DV = 0.01
Z25 = float(ndtri(0.75))
Z5 = float(ndtri(0.95))
SIG_FLOOR = 0.05


def pivots(atm: float, rr: float, bf: float, tau: float = TAU7) -> tuple[np.ndarray, np.ndarray]:
    sp, sc = atm + bf - rr / 2.0, atm + bf + rr / 2.0
    rt = math.sqrt(tau)
    u = np.array([-Z25 * sp * rt + 0.5 * sp * sp * tau, 0.0, Z25 * sc * rt + 0.5 * sc * sc * tau])
    return u, np.array([sp, atm, sc])


def vv_vol(u: np.ndarray, up: np.ndarray, sp: np.ndarray, tau: float = TAU7) -> np.ndarray:
    """Castagna-Mercurio second-order vanna-volga implied vol at log-moneyness u (pivots up, sp; ATM is pivot 2)."""
    u1, u2, u3 = up
    s1, s2, s3 = sp
    u = np.asarray(u, float)
    y1 = (u2 - u) * (u3 - u) / ((u2 - u1) * (u3 - u1))
    y2 = (u - u1) * (u3 - u) / ((u2 - u1) * (u3 - u2))
    y3 = (u - u1) * (u - u2) / ((u3 - u1) * (u3 - u2))
    rt = s2 * math.sqrt(tau)

    def d12(x):
        d1 = (-x + 0.5 * s2 * s2 * tau) / rt
        return d1, d1 - rt

    a1, b1 = d12(u)
    p1, q1 = d12(u1)
    p3, q3 = d12(u3)
    D1 = y1 * s1 + y2 * s2 + y3 * s3 - s2
    D2 = y1 * p1 * q1 * (s1 - s2) ** 2 + y3 * p3 * q3 * (s3 - s2) ** 2
    dd = a1 * b1
    disc = s2 * s2 + dd * (2.0 * s2 * D1 + D2)
    small = np.abs(dd) < 1e-8
    with np.errstate(invalid="ignore", divide="ignore"):
        second = s2 + (-s2 + np.sqrt(np.where(disc > 0, disc, np.nan))) / np.where(small, 1.0, dd)
    limit = s2 + D1 + D2 / (2.0 * s2)                 # dd -> 0
    out = np.where(small, limit, second)
    out = np.where(np.isfinite(out), out, s2 + D1)    # undefined root -> first order
    return np.maximum(out, SIG_FLOOR)


def smile(u: np.ndarray, atm: float, rr: float, bf: float, tau: float = TAU7) -> np.ndarray:
    """VV inside the 5-delta strikes, C1 linear total variance outside (Lee-clipped slopes)."""
    up, sp = pivots(atm, rr, bf, tau)
    rt = math.sqrt(tau)
    uL = -Z5 * sp[0] * rt + 0.5 * sp[0] ** 2 * tau
    uR = Z5 * sp[2] * rt + 0.5 * sp[2] ** 2 * tau
    u = np.asarray(u, float)
    sig = vv_vol(np.clip(u, uL, uR), up, sp, tau)
    h = 1e-5
    out = sig.copy()
    for edge, side in ((uL, -1), (uR, 1)):
        w0 = vv_vol(np.array([edge]), up, sp, tau)[0] ** 2 * tau
        w1 = vv_vol(np.array([edge - side * h]), up, sp, tau)[0] ** 2 * tau
        slope = side * (w0 - w1) / h                     # dw/du at the edge (one-sided, inside)
        slope = min(max(slope, 0.0), 2.0) if side > 0 else max(min(slope, 0.0), -2.0)
        m = (u > uR) if side > 0 else (u < uL)
        w = np.maximum(w0 + slope * (u[m] - edge), (SIG_FLOOR ** 2) * tau)
        out[m] = np.sqrt(w / tau)
    return out


def call_norm(u: np.ndarray, sig: np.ndarray, tau: float = TAU7) -> np.ndarray:
    sw = sig * math.sqrt(tau)
    d1 = (-u + 0.5 * sw * sw) / sw
    return ndtr(d1) - np.exp(u) * ndtr(d1 - sw)


def rnd_v(atm: float, rr: float, bf: float, tau: float = TAU7) -> tuple[np.ndarray, dict]:
    """Density of v = u / s on the common grid V (s = atm sqrt(tau)), and diagnostics."""
    s = atm * math.sqrt(tau)
    du = s * DV
    ue = s * np.concatenate([[V[0] - DV], V, [V[-1] + DV]])
    c = call_norm(ue, smile(ue, atm, rr, bf, tau), tau)
    c1 = (c[2:] - c[:-2]) / (2 * du)
    c2 = (c[2:] - 2 * c[1:-1] + c[:-2]) / (du * du)
    u = s * V
    fu = (c2 - c1) * np.exp(-u)
    neg = float(-fu[fu < 0].sum() * du)
    raw_mass = float(fu.sum() * du)
    fu = np.maximum(fu, 0.0)
    mass = fu.sum() * du
    fv = fu * s / mass
    mean_u = float((u * fv).sum() * DV)
    return fv, {"s": s, "neg_mass": neg, "raw_mass": raw_mass, "mean_u": mean_u, "mean_v": mean_u / s}


def rnd_batch(atm: np.ndarray, rr: np.ndarray, bf: np.ndarray, tau: float = TAU7) -> tuple[np.ndarray, dict]:
    n = len(atm)
    F = np.zeros((n, len(V)))
    diag = {k: np.full(n, np.nan) for k in ("s", "neg_mass", "raw_mass", "mean_u", "mean_v")}
    for i in range(n):
        if not (np.isfinite(atm[i]) and np.isfinite(rr[i]) and np.isfinite(bf[i])) or atm[i] <= 0:
            F[i] = np.nan
            continue
        F[i], d = rnd_v(float(atm[i]), float(rr[i]), float(bf[i]), tau)
        for k, x in d.items():
            diag[k][i] = x
    return F, diag


def cdf_v(F: np.ndarray) -> np.ndarray:
    """Cumulative distribution on V (trapezoid), rows normalised to end at 1."""
    c = np.concatenate([np.zeros((F.shape[0], 1)), np.cumsum(0.5 * (F[:, 1:] + F[:, :-1]) * DV, axis=1)], axis=1)
    return c / c[:, -1:]


def interp_rows(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation of A (n, len(V)) at x (n,) given on the V scale; NaN outside the grid."""
    pos = (x - V[0]) / DV
    i = np.floor(pos).astype(np.int64)
    ok = (i >= 0) & (i < len(V) - 1) & np.isfinite(x)
    i = np.clip(i, 0, len(V) - 2)
    w = pos - i
    r = np.arange(A.shape[0])
    out = A[r, i] * (1 - w) + A[r, i + 1] * w
    return np.where(ok, out, np.nan)
