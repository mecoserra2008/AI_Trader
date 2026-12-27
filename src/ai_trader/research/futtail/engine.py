"""FUTTAIL engine (block FUTTAIL, registered 11dea6d): the V11 portfolio loop of v11u.fastv11.simulate (itself a copy of
trendsr.engine.simulate) on the 46 official markets, with two hooks and no other change:

  * scale_fn(t, u) -> per-market multipliers applied to the TARGET position E x k x gdd before truncation and the buffer,
    where u = k x gdd x sigma are the target risk units (S1 / S3 group caps);
  * phi (T,) -> a uniform per-session multiplier on every market's target (P-UNI / P-RAND placebos).

With neither hook the loop is the official V11 (D-FUTTAIL-0 (e); tests/test_futtail.py). Also returns what the anatomy
needs: per-market net P&L, held contracts, NAV, costs, traded notional and the per-session ex-ante risk ratio phi of a
scale_fn run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.trendsr import engine as E


def simulate(pre, scale_fn=None, phi: np.ndarray | None = None, SIGNAL: np.ndarray | None = None) -> dict:
    from ai_trader.research.v11u import fastv11 as F

    cfg = pre.cfg
    T, K = pre.M.shape
    C = np.ones((T, K), np.int32)
    SIGNAL = F.signals(pre, C) if SIGNAL is None else SIGNAL
    U = C > 0
    sizeable = np.isfinite(SIGNAL) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    uni = pre.tradable & began & pre.alive & U & pre.ok
    act = uni & sizeable
    cf = np.where(uni, C, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    wcopy = np.where(uni, (1.0 / np.maximum(n_act, 1))[:, None], 0.0)
    W = wcopy * cf
    wcw = (W * W).sum(axis=1) + 2.0 * (W[:, pre.iu] * W[:, pre.ju] * pre.corr).sum(axis=1)
    wcw = np.where(n_act > 0, wcw, np.nan)
    idm = np.ones(T)
    g = np.isfinite(wcw) & (wcw > E.IDM_VAR_FLOOR)
    idm[g] = np.minimum(E.IDM_CAP, 1.0 / np.sqrt(wcw[g]))
    gvol = np.where(np.isfinite(pre.gvol), pre.gvol, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (np.where(act, SIGNAL, 0.0) / E.SIGNAL_PHI) * (cfg.tau * wcopy * idm[:, None]) / np.where(pre.sigma > 0, pre.sigma, np.nan)
        k = k * gvol
    k = np.where(np.isfinite(k) & act, k, 0.0)
    sig = np.where(np.isfinite(pre.sigma), pre.sigma, 0.0)

    C_, O_ = E._ffill(pre.contc), E._ffill(pre.conto)
    hb = pre.has_bar
    gapP = np.zeros_like(C_)
    gapP[1:] = O_[1:] - C_[:-1]
    dayP = C_ - O_
    gapP = np.where(hb, np.nan_to_num(gapP), 0.0)
    dayP = np.where(hb, np.nan_to_num(dayP), 0.0)
    fx = E._ffill(pre.fx)
    px = E._ffill(pre.raw)
    ps = pre.mult
    rf = pre.rf_next
    Cm = C.astype(np.float64)

    nav = np.full(T, np.nan)
    pnl = np.zeros(T)
    cost = np.zeros(T)
    traded_notional = np.zeros(T)
    Npos = np.zeros((T, K))
    cumc = np.zeros((T + 1, K))
    gapN = np.zeros((T, K))
    inst = np.zeros((T, K))
    phi_out = np.ones(T)
    own_last = np.zeros(K)
    own_prev = np.zeros(K)
    cost_pending = np.zeros(K)
    qprev = np.zeros(K)
    Nprev = np.zeros(K)
    E_ = cfg.nav0
    for t in range(T):
        nav[t] = E_
        if cfg.use_gdd and t >= 2:
            lo = max(0, t - 1 - E.GDD_LOOKBACK)
            span = (cumc[t - 1] - cumc[lo]) if (t - 1 - lo) == E.GDD_LOOKBACK else np.zeros(K)
            den = E_ * wcopy[t] * idm[t]
            dd = np.divide(span, den, out=np.zeros(K), where=np.isfinite(den) & (den > 0))
            gdd = 1.0 - (1.0 - E.GDD_FLOOR) / (1.0 + np.exp(-E.GDD_STEEPNESS * (E.GDD_THRESHOLD - dd)))
        else:
            gdd = np.ones(K)
        if E_ > 0:
            mult = np.ones(K)
            if scale_fn is not None:
                s, ph = scale_fn(t, k[t] * gdd * sig[t])
                mult = mult * s
                phi_out[t] = ph
            if phi is not None:
                mult = mult * phi[t]
            want = np.trunc(E_ * k[t] * gdd * mult)
            want = np.where(np.abs(want - qprev) > E.BUFFER * np.abs(qprev), want, qprev)
            q = np.where(act[t], want, np.where(U[t], qprev, 0.0))
            N = Cm[t] * q
            traded = np.where(pre.rolled[t] & hb[t], np.abs(Nprev) + np.abs(N), np.abs(N - Nprev))
            c_t = traded * pre.cost_side[t]
            c_t = np.where(np.isfinite(c_t), c_t, 0.0)
            tn = np.abs(N - Nprev) * px[t] * ps * fx[t]
            traded_notional[t] = float(np.nansum(tn))
            Npos[t] = N
            qprev = q
            Nprev = N
        else:
            c_t = np.zeros(K)
        b = hb[t]
        own_prev = np.where(b, own_last, own_prev)
        own_last = np.where(b, Npos[t], own_last)
        if t + 1 < T:
            gapN[t + 1] = own_prev
        cost_pending = cost_pending + c_t
        if t + 1 < T:
            fill = np.where(hb[t + 1], cost_pending, 0.0)
            cost[t + 1] = float(fill.sum())
            cost_pending = cost_pending - fill
            gi = (gapN[t + 1] * gapP[t + 1] + Npos[t] * dayP[t + 1]) * ps * fx[t + 1]
            gi = np.where(np.isfinite(gi), gi, 0.0)
            cumc[t + 1] = cumc[t] + gi / np.maximum(Cm[t], 1.0)
            inst[t + 1] = gi - fill
            pnl[t + 1] = float(gi.sum())
            E_ = E_ + pnl[t + 1] - cost[t + 1] + E_ * rf[t]
    base = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] - cost[1:]) / base
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    navs = pd.Series(nav, index=pre.dates)
    inst_f = pd.DataFrame(inst, index=pre.dates, columns=pre.names).div(navs.shift(1), axis=0)
    gross_notional = np.nansum(np.abs(Npos) * px * ps * fx, axis=1)
    return {"net": pd.Series(net, index=pre.dates).iloc[t0:], "t0": t0, "N": Npos, "nav": nav, "inst": inst_f.iloc[t0:],
            "cost": cost, "traded_notional": traded_notional, "gross": gross_notional / nav, "phi": phi_out, "idm": idm,
            "SIGNAL": SIGNAL, "k": k}
