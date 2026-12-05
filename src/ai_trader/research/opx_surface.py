"""OPX pricing and smile fitting (Black-76 on the forward, Deribit inverse helpers, svi_v2 smile).

The smile fit is a verbatim port of the trend-following folder's `research/btc_options/harness/surface.py` (`_fit_smile`,
`svi_total_var`, `svi_butterfly_g`, `_fit_svi`, `fit_expiry`, `Smile.sig_x`) and `harness/pricing.py` (`implied_vol`,
`forward_from_inverse_trade`), read-only, so that the "folder model" marks in the OPX retest use the folder's own svi_v2.
Only changes: `_fit_svi` accepts warm starts (used for the 5-minute real-smile refits), and `sig_x` is vectorised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

YEAR = 365.0
DAY_MS = 86_400_000
H_MS = 3_600_000
MIN_STRIKES = 4
X_PAD = 0.25
SIG_FLOOR = 0.05
SVI_MIN_STRIKES = 6
SVI_G_TOL = -0.01
SVI_RMSE_TOL = 0.001
SQ2PI = math.sqrt(2 * math.pi)


# ------------------------------------------------------------------ Black-76
def b76(F, K, tau, sig, cp):
    """Vectorised Black-76 (USD per 1 BTC): price, delta, gamma, vega."""
    F = np.asarray(F, float); K = np.asarray(K, float)
    tau = np.maximum(np.asarray(tau, float), 1e-10)
    sig = np.maximum(np.asarray(sig, float), 1e-6)
    s = np.asarray(cp, float)
    vt = sig * np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * vt ** 2) / vt
    d2 = d1 - vt
    pdf = np.exp(-0.5 * d1 ** 2) / SQ2PI
    price = s * (F * ndtr(s * d1) - K * ndtr(s * d2))
    return price, s * ndtr(s * d1), pdf / (F * vt), F * pdf * np.sqrt(tau)


def b76_price(F, K, tau, sig, cp):
    return b76(F, K, tau, sig, cp)[0]


def implied_vol(price, F, K, tau, cp, lo=0.01, hi=5.0, iters=60):
    price = np.asarray(price, float)
    F, K, tau, s = (np.broadcast_to(np.asarray(x, float), price.shape) for x in (F, K, tau, cp))
    a = np.full(price.shape, lo); b = np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        up = b76_price(F, K, tau, m, s) > price
        b = np.where(up, m, b); a = np.where(up, a, m)
    iv = 0.5 * (a + b)
    intr = np.maximum(s * (F - K), 0.0)
    bad = (price <= intr + 1e-12) | (iv >= hi * 0.999) | (iv <= lo * 1.001) | ~np.isfinite(price)
    return np.where(bad, np.nan, iv)


def forward_from_inverse_trade(price_btc, iv, K, tau, cp, S, lo=0.6, hi=1.8, iters=60):
    price_btc = np.asarray(price_btc, float)
    s = np.broadcast_to(np.asarray(cp, float), price_btc.shape)
    S = np.broadcast_to(np.asarray(S, float), price_btc.shape)
    a, b = lo * S, hi * S
    for _ in range(iters):
        m = 0.5 * (a + b)
        f = b76_price(m, K, tau, iv, s) / m - price_btc
        go_down = (f > 0) == (s > 0)
        b = np.where(go_down, m, b); a = np.where(go_down, a, m)
    Fm = 0.5 * (a + b)
    ok = (np.abs(Fm / S - lo) > 1e-3) & (np.abs(Fm / S - hi) > 1e-3)
    return np.where(ok, Fm, np.nan)


# ------------------------------------------------------------------ smile fits (folder port)
def _fit_smile(x, iv, w):
    A = np.column_stack([np.ones_like(x), x, x * x])
    keep = np.ones(len(x), bool)
    th = None
    for _ in range(2):
        sw = np.sqrt(w[keep])
        th, *_ = np.linalg.lstsq(A[keep] * sw[:, None], iv[keep] * sw, rcond=None)
        r = iv - A @ th
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-4
        keep = np.abs(r) <= max(4.0 * s, 0.01)
        if keep.sum() < MIN_STRIKES:
            keep[:] = True
            break
    r = iv - A @ th
    rmse = float(np.sqrt(np.average(r[keep] ** 2, weights=w[keep])))
    return th, rmse, int(keep.sum())


def svi_total_var(p, k):
    vmin, b, rho, m, s = p
    a = vmin - b * s * math.sqrt(max(1.0 - rho * rho, 0.0))
    d = np.asarray(k, float) - m
    return a + b * (rho * d + np.sqrt(d * d + s * s))


def svi_butterfly_g(p, k):
    vmin, b, rho, m, s = p
    a = vmin - b * s * math.sqrt(max(1.0 - rho * rho, 0.0))
    k = np.asarray(k, float)
    d = k - m
    r = np.sqrt(d * d + s * s)
    w = np.maximum(a + b * (rho * d + r), 1e-12)
    w1 = b * (rho + d / r)
    w2 = b * s * s / r ** 3
    return (1.0 - k * w1 / (2.0 * w)) ** 2 - w1 * w1 / 4.0 * (1.0 / w + 0.25) + w2 / 2.0


def _fit_svi(x, iv, w, tau, starts=None):
    st = math.sqrt(tau)
    k_all = x * st
    kg = np.linspace((x.min() - X_PAD) * st, (x.max() + X_PAD) * st, 41)

    def solve(keep, p_starts):
        k, y, sw = k_all[keep], iv[keep], np.sqrt(w[keep])

        def res(p):
            sig = np.sqrt(np.maximum(svi_total_var(p, k), 1e-10) / tau)
            g = svi_butterfly_g(p, kg)
            lee = max(p[1] * (1.0 + abs(p[2])) - 2.0, 0.0)
            return np.concatenate([(sig - y) * sw, 10.0 * np.minimum(g, 0.0), [10.0 * lee]])
        kr = max(k.max() - k.min(), 0.02)
        lb = np.array([1e-6 * tau, 1e-6, -0.999, k.min() - kr, 1e-4 * st])
        ub = np.array([16.0 * tau, 5.0, 0.999, k.max() + kr, 5.0 * kr])
        best = None
        for p0 in p_starts:
            p0 = np.clip(np.asarray(p0, float), lb + 1e-9, ub - 1e-9)
            try:
                r = least_squares(res, p0, bounds=(lb, ub), method="trf", x_scale="jac", max_nfev=400)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.all(np.isfinite(r.x)) and (best is None or r.cost < best.cost):
                best = r
        return best

    i0 = int(np.argmin(np.abs(k_all)))
    atm = float(iv[i0])
    kr = max(k_all.max() - k_all.min(), 0.02)
    default = [[0.95 * atm * atm * tau, max(0.5 * atm * st, 1e-3), rho0, 0.0, s0 * kr / 2]
               for s0 in (0.1, 0.3, 1.0) for rho0 in (-0.3, 0.2)]
    keep = np.ones(len(x), bool)
    best = solve(keep, starts) if starts is not None else None   # warm start (5-minute refits) first
    if best is None:  # no warm start or it failed: the folder's 6 starts
        b0 = solve(keep, default)
        if b0 is not None and (best is None or b0.cost < best.cost):
            best = b0
    if best is None:
        return None
    r = iv - np.sqrt(np.maximum(svi_total_var(best.x, k_all), 1e-10) / tau)
    s = 1.4826 * np.median(np.abs(r)) + 1e-4
    keep2 = np.abs(r) <= max(4.0 * s, 0.01)
    if (~keep2).any() and keep2.sum() >= SVI_MIN_STRIKES:
        b2 = solve(keep2, [best.x])
        if b2 is not None:
            best, keep = b2, keep2
    p = best.x
    r = iv - np.sqrt(np.maximum(svi_total_var(p, k_all), 1e-10) / tau)
    rmse = float(np.sqrt(np.average(r[keep] ** 2, weights=w[keep])))
    return p, rmse, int(keep.sum()), float(svi_butterfly_g(p, kg).min())


@dataclass
class Smile:
    tau: float
    a: float
    b: float
    c: float
    x_lo: float
    x_hi: float
    kind: str = "quad"
    svi: tuple | None = None
    rmse: float = float("nan")
    n_strikes: int = 0

    def sig_x(self, x):
        x = np.clip(np.asarray(x, float), self.x_lo - X_PAD, self.x_hi + X_PAD)
        if self.kind == "svi":
            vmin, b, rho, m, s = self.svi
            a = vmin - b * s * math.sqrt(1.0 - rho * rho)
            d = x * math.sqrt(self.tau) - m
            w = a + b * (rho * d + np.sqrt(d * d + s * s))
            return np.maximum(np.sqrt(np.maximum(w, 0.0) / self.tau), SIG_FLOOR)
        return np.maximum(self.a + self.b * x + self.c * x * x, SIG_FLOOR)


def fit_smile(x, iv, n, tau, warm=None) -> Smile | None:
    """svi_v2 smile from per-strike (x, iv, n) (folder fit_expiry rules). None if < MIN_STRIKES strikes."""
    x = np.asarray(x, float); iv = np.asarray(iv, float); w = np.log1p(np.asarray(n, float))
    if len(x) < MIN_STRIKES:
        return None
    th, rmse_q, _ = _fit_smile(x, iv, w)
    sm = Smile(tau, float(th[0]), float(th[1]), float(th[2]), float(x.min()), float(x.max()), "quad", None, rmse_q, len(x))
    if len(x) < SVI_MIN_STRIKES:
        return sm
    f = _fit_svi(x, iv, w, tau, starts=[warm] if warm is not None else None)
    if f is None:
        return sm
    p, rmse_s, _, gmin = f
    if gmin < SVI_G_TOL or rmse_s > rmse_q + SVI_RMSE_TOL:
        return sm
    sm.kind, sm.svi, sm.rmse = "svi", tuple(float(v) for v in p), rmse_s
    return sm
