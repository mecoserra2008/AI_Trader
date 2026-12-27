"""V11U fast engine (registered ae39979): the TRENDSR V11 rule (Cfg(sleeves=('trend',))) on a (session x market)
universe mask, with everything that does not depend on the universe computed once.

Universe-free (precomputed on the U47 union grid): per-instrument TS EWMAC and its normalisation, the 256-day return,
daily returns, blended vol, the vol gate, prices / rolls / costs / FX, and every pairwise EWM correlation of daily returns
used by the IDM (span 512, min 256; NaN -> 1 as engine.ewm_corr_sum).
Universe-dependent (per run): the XS z of the 256-day return over IN-UNIVERSE markets, the trend / master normalisation
and smoothing, 1/n, the IDM over in-universe markets, and the portfolio loop (a line-by-line copy of engine.simulate,
plus: a market leaving the universe is closed (target 0); a market can carry a multiplicity c (bootstrap duplicate =
c copies at their own 1/n weight, counted at correlation 1 in the IDM); optional per-class equal-risk weights).

With the official 46 markets (c = 1) this reproduces trendsr V11_trendonly exactly (tests/test_v11u.py, reconcile()).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.research.trendsr import engine as E


@dataclass
class Pre:
    dates: pd.DatetimeIndex
    names: list
    cls: np.ndarray            # class label per column
    rows: list                 # own grid rows per column
    tsn: list                  # normalised TS per column (own rows)
    M: np.ndarray              # 256-day return (T, K)
    ret: np.ndarray
    sigma: np.ndarray
    gvol: np.ndarray
    contc: np.ndarray
    conto: np.ndarray
    raw: np.ndarray
    fx: np.ndarray
    has_bar: np.ndarray
    rolled: np.ndarray
    mult: np.ndarray
    cost_side: np.ndarray
    corr: np.ndarray           # (T, P) pairwise EWM corr, NaN -> 1.0
    iu: np.ndarray
    ju: np.ndarray
    ok: np.ndarray             # (T, K) finite sd > 0
    tradable: np.ndarray
    alive: np.ndarray
    rf_next: np.ndarray
    cfg: E.Cfg


def precompute(frames: dict, meta: dict, fx: dict, rf: pd.Series | None, cfg: E.Cfg | None = None) -> Pre:
    from scipy.signal import lfilter

    cfg = cfg or E.Cfg(sleeves=("trend",))
    names = sorted(frames)
    sigs = {n: E.instrument_signals(frames[n], cfg) for n in names}
    grid = pd.DatetimeIndex(sorted(set().union(*[set(frames[n].index) for n in names])))
    T, K = len(grid), len(names)
    pos = {d: i for i, d in enumerate(grid)}
    rows = [np.array([pos[d] for d in frames[n].index]) for n in names]

    def panel(col, src="sig"):
        a = np.full((T, K), np.nan)
        for k, n in enumerate(names):
            s = sigs[n][col] if src == "sig" else frames[n][col]
            a[rows[k], k] = s.to_numpy(dtype=float)
        return a

    tsn = [E.normalise_signal(sigs[n]["TS_trend"].to_numpy(), cap=None) for n in names]
    M = panel("r256")
    ret = panel("daily_ret")
    gvol = panel("s_g_vol")
    vol_abs = panel("daily_vol_abs")
    contc = np.full((T, K), np.nan)
    conto = np.full((T, K), np.nan)
    raw = np.full((T, K), np.nan)
    has_bar = np.zeros((T, K), bool)
    rolled = np.zeros((T, K), bool)
    FX = np.ones((T, K))
    mult = np.array([meta[n]["mult"] for n in names], float)
    for k, n in enumerate(names):
        f = frames[n]
        idx = rows[k]
        contc[idx, k] = f["adj"].to_numpy(float)
        conto[idx, k] = (f["open"] + (f["adj"] - f["close"])).to_numpy(float)
        raw[idx, k] = f["close"].to_numpy(float)
        has_bar[idx, k] = True
        rc = f["rollcost"].to_numpy(bool) if "rollcost" in f else f["roll"].to_numpy(bool)
        rolled[idx, k] = rc
        ccy = meta[n].get("ccy", "USD")
        if fx is not None and ccy != "USD":
            FX[:, k] = fx[ccy].reindex(grid).ffill().to_numpy(float)
    cs = np.zeros((T, K))
    for k, n in enumerate(names):
        tl, cu = meta[n]["cost_side"]
        cs[:, k] = tl * np.where(np.isfinite(FX[:, k]), FX[:, k], np.nan) + cu
    sigma = vol_abs * mult[None, :] * np.sqrt(cfg.ppy) * FX
    # pairwise EWM correlations (engine.ewm_corr_sum internals, stored)
    decay = 1.0 - 2.0 / (E.IDM_CORR_SPAN + 1.0)
    mask = np.isfinite(ret)
    vals = np.where(mask, ret, 0.0)
    mf = mask.astype(np.float64)

    def acc(a, d):
        return lfilter([1.0], [1.0, -d], a, axis=0)

    sw, sw2 = acc(mf, decay), acc(mf, decay * decay)
    sx, sxx = acc(vals * mf, decay), acc(vals * vals * mf, decay)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = sx / sw
        var = sxx / sw - m * m
        den = sw * sw - sw2
        var = np.where(den > 0, var * (sw * sw) / den, np.nan)
    var = np.where(np.cumsum(mf, axis=0) >= max(E.IDM_MIN_PERIODS, 1), var, np.nan)
    sd = np.sqrt(np.clip(var, 0.0, None))
    ok = np.isfinite(sd) & (sd > 0)
    iu, ju = np.triu_indices(K, k=1)
    corr = np.empty((T, len(iu)))
    for s in range(0, len(iu), 8):
        i, j = iu[s:s + 8], ju[s:s + 8]
        both = mf[:, i] * mf[:, j]
        xi, xj = vals[:, i] * both, vals[:, j] * both
        b_sw, b_sw2 = acc(both, decay), acc(both, decay * decay)
        b_sx, b_sy, b_sxy = acc(xi, decay), acc(xj, decay), acc(xi * xj, decay)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = b_sxy / b_sw - (b_sx / b_sw) * (b_sy / b_sw)
            dd = b_sw * b_sw - b_sw2
            cov = np.where(dd > 0, cov * (b_sw * b_sw) / dd, np.nan)
            c = cov / (sd[:, i] * sd[:, j])
        c = np.where(np.cumsum(both, axis=0) >= max(E.IDM_MIN_PERIODS, 1), c, np.nan)
        c = np.clip(c, -1.0, 1.0)
        corr[:, s:s + 8] = np.where(np.isfinite(c), c, 1.0)
    seen = np.cumsum(np.isfinite(contc), axis=0)
    after = np.array([str(d.date()) >= cfg.start_date for d in grid])[:, None]
    tradable = (seen >= cfg.min_sessions) & after
    last_bar = np.where(has_bar.any(axis=0), has_bar.shape[0] - 1 - np.argmax(has_bar[::-1], axis=0), -1)
    alive = np.arange(T)[:, None] <= last_bar[None, :]
    rfn = E.rf_accrual(grid, rf) if rf is not None else np.zeros(T)
    cls = np.array([meta[n]["cls"] for n in names])
    return Pre(grid, names, cls, rows, tsn, M, ret, sigma, gvol, contc, conto, raw, FX, has_bar, rolled, mult, cs, corr, iu, ju,
               ok, tradable, alive, rfn, cfg)


def year_mask(pre: Pre, sets: dict[int, dict[str, int] | list[str]], first_year: int | None = None) -> np.ndarray:
    """(T, K) multiplicity mask from yearly sets {year: [names] or {name: copies}}; years before the first set use it."""
    T, K = len(pre.dates), len(pre.names)
    col = {n: k for k, n in enumerate(pre.names)}
    C = np.zeros((T, K), np.int32)
    yrs = pre.dates.year.to_numpy()
    ys = sorted(sets)
    for y in np.unique(yrs):
        yy = max([s for s in ys if s <= y], default=ys[0])
        st = sets[yy]
        st = {n: 1 for n in st} if not isinstance(st, dict) else st
        rws = yrs == y
        for n, c in st.items():
            C[rws, col[n]] = c
    return C


def signals(pre: Pre, C: np.ndarray) -> np.ndarray:
    """SIGNAL (T, K) for the universe multiplicity mask C (XS over in-universe markets, c-weighted)."""
    M = pre.M
    fin = np.isfinite(M)
    w = np.where(fin, C, 0).astype(np.float64)
    n = w.sum(axis=1)
    Mz = np.where(fin, M, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (w * Mz).sum(axis=1) / n
        var = (w * (Mz - mean[:, None]) ** 2).sum(axis=1) / (n - 1)
    std = np.sqrt(var)
    good = (n >= max(E.XS_MIN_INSTS, 2)) & np.isfinite(std) & (std != 0)
    Z = np.full(M.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        Zg = (M - mean[:, None]) / std[:, None]
    Z[good] = Zg[good]
    T, K = M.shape
    S = np.full((T, K), np.nan)
    for k in range(K):
        r = pre.rows[k]
        xs = Z[r, k]
        xsn = E.normalise_signal(xs, cap=None)
        trend = np.clip(0.5 * pre.tsn[k] + 0.5 * xsn, -E.SIGNAL_CAP, E.SIGNAL_CAP)
        master = E.normalise_signal(trend)
        sm = E.ewm_alpha_noadjust_nan(master, 0.5)
        S[r, k] = np.clip(sm, -E.SIGNAL_CAP, E.SIGNAL_CAP)
    return S


def simulate(pre: Pre, C: np.ndarray, class_eq: bool = False, SIGNAL: np.ndarray | None = None, keep_inst: bool = False) -> dict:
    cfg = pre.cfg
    SIGNAL = signals(pre, C) if SIGNAL is None else SIGNAL
    T, K = SIGNAL.shape
    U = C > 0
    sizeable = np.isfinite(SIGNAL) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    uni = pre.tradable & began & pre.alive & U & pre.ok
    act = uni & sizeable
    cf = np.where(uni, C, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    if class_eq:
        wc = np.zeros((T, K))
        for c in np.unique(pre.cls):
            m = (pre.cls == c)[None, :] & uni
            nc = m.sum(axis=1)
            wc += np.where(m, 1.0 / np.maximum(nc, 1)[:, None], 0.0)
        ncls = np.stack([((pre.cls == c)[None, :] & uni).any(axis=1) for c in np.unique(pre.cls)], axis=1).sum(axis=1)
        wcopy = np.where(uni, wc / np.maximum(ncls, 1)[:, None], 0.0)
    else:
        wcopy = np.where(uni, (1.0 / np.maximum(n_act, 1))[:, None], 0.0)
    W = wcopy * cf                                          # total weight per market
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

    C_, O_ = E._ffill(pre.contc), E._ffill(pre.conto)
    hb = pre.has_bar
    gapP = np.zeros_like(C_)
    gapP[1:] = O_[1:] - C_[:-1]
    dayP = C_ - O_
    gapP = np.where(hb, np.nan_to_num(gapP), 0.0)
    dayP = np.where(hb, np.nan_to_num(dayP), 0.0)
    fx = E._ffill(pre.fx)
    ps = pre.mult
    rf = pre.rf_next
    Cm = C.astype(np.float64)

    nav = np.full(T, np.nan)
    pnl = np.zeros(T)
    cost = np.zeros(T)
    Npos = np.zeros((T, K))
    cumc = np.zeros((T + 1, K))
    gapN = np.zeros((T, K))
    inst = np.zeros((T, K)) if keep_inst else None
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
            want = np.trunc(E_ * k[t] * gdd)
            want = np.where(np.abs(want - qprev) > E.BUFFER * np.abs(qprev), want, qprev)
            q = np.where(act[t], want, np.where(U[t], qprev, 0.0))
            N = Cm[t] * q
            traded = np.where(pre.rolled[t] & hb[t], np.abs(Nprev) + np.abs(N), np.abs(N - Nprev))
            c_t = traded * pre.cost_side[t]
            c_t = np.where(np.isfinite(c_t), c_t, 0.0)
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
            if keep_inst:
                inst[t + 1] = gi - fill
            pnl[t + 1] = float(gi.sum())
            E_ = E_ + pnl[t + 1] - cost[t + 1] + E_ * rf[t]
    base = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] - cost[1:]) / base
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    out = {"net": pd.Series(net, index=pre.dates).iloc[t0:], "n_act": n_act, "idm": idm, "t0": t0}
    if keep_inst:
        out["N"] = Npos
        out["inst"] = pd.DataFrame(inst, index=pre.dates, columns=pre.names).div(pd.Series(nav, index=pre.dates).shift(1), axis=0).iloc[t0:]
    return out


def run(pre: Pre, sets_or_mask, class_eq: bool = False, keep_inst: bool = False) -> dict:
    C = sets_or_mask if isinstance(sets_or_mask, np.ndarray) else year_mask(pre, sets_or_mask)
    return simulate(pre, C, class_eq=class_eq, keep_inst=keep_inst)
