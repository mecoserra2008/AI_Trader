"""TRENDSR engine: a line-by-line port of the published Live book (Lucas-Joly-GH/trends-research, commit e91a7f3):
Live/2_Engine/trading_book.py (signals) and Live/3_Portfolio/portfolio.py (sizing, gates, buffer, costs, P&L).

Port notes (spec: research/programs/trendsr_spec_2026-12-22.md, which cites file:line for every constant):
  * signals are computed per instrument on its own sessions, then aligned on the union grid (as theirs);
  * polars null semantics are reproduced with NaN (a NaN in any of the four sleeves makes Sign_raw NaN), EXCEPT the carry
    sleeve, which is set to 0 where no carry estimate exists (registered deviation: yfinance has no second contract);
  * positions are whole contracts (np.trunc) for futures, fractional for ETFs / crypto;
  * P&L day t+1 = N[t-1] x (O_{t+1} - C_t) + N[t] x (C_{t+1} - O_{t+1}) on the Panama (additive) series (decision at the
    close of t, fill at the open of t+1), x multiplier x FX; costs = |dN| x per-side cost (both legs on a roll day).

Pure numpy / pandas, deterministic, no fitted parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants (trading_book.py:88-129, portfolio.py:23-42)
EWMAC_PAIRS = ((16, 64), (32, 128), (64, 256))
VOL_EWM_SPAN, VOL_EWM_MIN, VOL_ROLL_WINDOW, VOL_ROLL_MIN = 32, 32, 2560, 256
VOL_W_SHORT, VOL_W_LONG = 0.70, 0.30
GVOL_SPAN, GVOL_STEEPNESS, GVOL_TRIGGER, GVOL_FLOOR = 64, 10.0, 1.0, 0.50
VOV_INNER, VOV_OUTER, VOV_AVG, VOV_DIR = 21, 64, 256, 64
SIGNAL_PHI, SIGNAL_W, SIGNAL_CAP = 10.0, 256, 20.0
FDM_CORR_SPAN, FDM_MIN_PERIODS, FDM_FLOOR, FDM_CAP, FDM_VAR_FLOOR = 512, 256, 1.0, 2.0, 0.01
XS_LOOKBACK, XS_MIN_INSTS = 256, 3
SKEW_WINDOW = 256
TAU = 0.20
IDM_CAP, IDM_CORR_SPAN, IDM_MIN_PERIODS, IDM_VAR_FLOOR = 4.0, 512, 256, 0.01
GDD_LOOKBACK, GDD_THRESHOLD, GDD_STEEPNESS, GDD_FLOOR = 64, -0.10, 10.0, 0.50
BUFFER = 0.10
MIN_SESSIONS = 256 * 5
NAV0 = 100_000_000.0


@dataclass(frozen=True)
class Cfg:
    lb_mult: float = 1.0               # lookback neighbourhood: scales EWMAC pairs, skew, VoV windows, XS lookback
    min_sessions: int = MIN_SESSIONS
    ppy: float = 256.0                 # annualisation used in SIZING (their TRADING_DAYS_YEAR); crypto 365 / 2190
    tau: float = TAU
    use_gvol: bool = True
    use_gdd: bool = True
    use_buffer: bool = True
    sleeves: tuple = ("trend", "carry", "skew", "vov")
    exec_mode: str = "open"            # 'open' (next open, theirs) | 'close' (next close, one-session lag)
    integer: bool = True               # whole contracts
    nav0: float = NAV0
    long_only: bool = False            # benchmark B1: forecast = +10 wherever the instrument is sizeable
    start_date: str = "1900-01-01"


def _lb(x: int, m: float) -> int:
    return max(2, int(round(x * m)))


# ------------------------------------------------------------------------------------------------ primitives (ported)
def ewm_mean_noadjust(x: np.ndarray, alpha: float) -> np.ndarray:
    """polars ewm_mean(alpha, adjust=False) on a NaN-free (from first finite) series."""
    out = np.full(len(x), np.nan)
    m = np.nan
    for i, v in enumerate(x):
        if np.isfinite(v):
            m = v if not np.isfinite(m) else (1 - alpha) * m + alpha * v
        out[i] = m
    return out


def normalise_signal(f: np.ndarray, phi: float = SIGNAL_PHI, window: int = SIGNAL_W, cap: float | None = SIGNAL_CAP) -> np.ndarray:
    """trading_book.py:205-225 verbatim in numpy."""
    x = np.asarray(f, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.full(x.size, np.nan)
    filled = x.copy()
    first = int(np.argmax(fin))
    filled[first:] = np.where(fin[first:], filled[first:], 0.0)
    present = np.isfinite(filled)
    num = pd.Series(np.where(present, np.abs(filled), 0.0)).rolling(window, min_periods=1).sum().to_numpy()
    den = pd.Series(present.astype(np.float64)).rolling(window, min_periods=1).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_abs = np.where(den >= window, num / np.maximum(den, 1.0), np.nan)
        out = filled * (phi / mean_abs)
        if cap is not None:
            out = np.clip(out, -cap, cap)
    return np.where(np.isfinite(out), out, np.nan)


def _blended_std(dx: pd.Series) -> pd.Series:
    short = dx.ewm(span=VOL_EWM_SPAN, adjust=True, min_periods=VOL_EWM_MIN, ignore_na=False).std(bias=False)
    long = dx.rolling(VOL_ROLL_WINDOW, min_periods=VOL_ROLL_MIN).std(ddof=1)
    return VOL_W_SHORT * short + VOL_W_LONG * long


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def instrument_signals(f: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """Per-instrument columns of trading_book.book_one on its own sessions. f needs: adj, close, carry."""
    m = cfg.lb_mult
    P = f["adj"].astype(float)
    C = f["close"].astype(float)
    out = pd.DataFrame(index=f.index)
    ts = None
    for a, b in EWMAC_PAIRS:
        fa, sb = _lb(a, m), _lb(b, m)
        d = ewm_mean_noadjust(P.to_numpy(), 2.0 / (fa + 1)) - ewm_mean_noadjust(P.to_numpy(), 2.0 / (sb + 1))
        ts = d if ts is None else ts + d
    out["TS_trend"] = ts / len(EWMAC_PAIRS)
    dP = P.diff()
    ret = dP / C.shift(1)
    out["daily_ret"] = ret
    sw = _lb(SKEW_WINDOW, m)
    out["-Skew"] = -ret.rolling(sw, min_periods=sw).skew()
    vol_abs = _blended_std(dP)
    out["daily_vol_abs"] = vol_abs
    fast = dP.ewm(span=GVOL_SPAN, adjust=True, min_periods=GVOL_SPAN, ignore_na=False).std(bias=False)
    z = GVOL_STEEPNESS * (fast / vol_abs - GVOL_TRIGGER)
    out["s_g_vol"] = (1.0 - (1.0 - GVOL_FLOOR) * _sigmoid(z.to_numpy())).astype(float)
    out["s_g_vol"] = out["s_g_vol"].fillna(1.0)
    wi, wo, wa, wd = _lb(VOV_INNER, m), _lb(VOV_OUTER, m), _lb(VOV_AVG, m), _lb(VOV_DIR, m)
    inner = ret.rolling(wi, min_periods=wi).std(ddof=1)
    smooth = inner.rolling(wo, min_periods=wo).std(ddof=1)
    mean_ann = smooth.rolling(wa, min_periods=wa).mean()
    ratio = -((smooth / mean_ann) - 1.0)
    prev = P.shift(wd)
    diff = (P - prev).to_numpy()
    scale = np.maximum(np.abs(P.to_numpy()), np.abs(prev.to_numpy()))
    diff = np.where(np.abs(diff) <= 1e-9 * np.maximum(scale, 1.0), 0.0, diff)
    direction = np.where(np.isnan(diff), np.nan, np.where(diff >= 0, 1.0, -1.0))
    out["VoV"] = direction * ratio.to_numpy()
    xl = _lb(XS_LOOKBACK, m)
    out["r256"] = (P - P.shift(xl)) / C.shift(xl)
    carry = f["carry"].astype(float) if "carry" in f else pd.Series(np.nan, index=f.index)
    out["Carry"] = carry
    cs = normalise_signal(carry.to_numpy())
    out["Carry_sign"] = np.where(np.isfinite(cs), cs, 0.0)      # registered deviation: no carry estimate -> 0
    out["Skew_sign"] = normalise_signal(out["-Skew"].to_numpy())
    out["VoV_sign"] = normalise_signal(out["VoV"].to_numpy())
    return out


def ewm_corr_matrix(X: np.ndarray, span: float, min_periods: int) -> np.ndarray:
    """trading_book.ewm_corr_4: (T, K, K) EWM correlation with unbiased weights, NaN-aware."""
    from scipy.signal import lfilter

    X = np.asarray(X, dtype=np.float64)
    T, K = X.shape
    alpha = 2.0 / (span + 1.0)
    decay = 1.0 - alpha
    mask = np.isfinite(X)
    vals = np.where(mask, X, 0.0)
    mf = mask.astype(np.float64)

    def acc(v, d):
        return lfilter([1.0], [1.0, -d], v, axis=0)

    cov = np.full((T, K, K), np.nan)
    for i in range(K):
        for j in range(i, K):
            both = mf[:, i] * mf[:, j]
            xi, xj = vals[:, i] * both, vals[:, j] * both
            sw, sw2 = acc(both, decay), acc(both, decay * decay)
            sx, sy, sxy = acc(xi, decay), acc(xj, decay), acc(xi * xj, decay)
            with np.errstate(invalid="ignore", divide="ignore"):
                mx, my = sx / sw, sy / sw
                c = sxy / sw - mx * my
                den = sw * sw - sw2
                c = np.where(den > 0, c * (sw * sw) / den, np.nan)
            c = np.where(np.cumsum(both) >= max(min_periods, 1), c, np.nan)
            cov[:, i, j] = c
            cov[:, j, i] = c
    d = np.sqrt(np.clip(np.einsum("tii->ti", cov), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / (d[:, :, None] * d[:, None, :])
    corr = np.clip(corr, -1.0, 1.0)
    idx = np.arange(K)
    corr[:, idx, idx] = np.where(np.isfinite(corr[:, idx, idx]), 1.0, np.nan)
    return corr


def pooled_fdm(means: np.ndarray, n_sleeves: int) -> np.ndarray:
    T = means.shape[0]
    fdm = np.ones(T)
    if n_sleeves < 2:
        return fdm
    corr = ewm_corr_matrix(means, FDM_CORR_SPAN, FDM_MIN_PERIODS)
    w = np.full(n_sleeves, 1.0 / n_sleeves)
    ok = ~np.isnan(corr).any(axis=(1, 2))
    vb = np.einsum("i,tij,j->t", w, np.where(np.isfinite(corr), corr, 0.0), w)
    good = ok & (vb > FDM_VAR_FLOOR)
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = np.clip(1.0 / np.sqrt(vb), FDM_FLOOR, FDM_CAP)
    fdm[good] = vals[good]
    return fdm


def ewm_alpha_noadjust_nan(x: np.ndarray, alpha: float) -> np.ndarray:
    """polars ewm_mean(alpha, adjust=False, ignore_nulls=False, min_samples=1): NaN in -> NaN out, state decays through gaps."""
    out = np.full(len(x), np.nan)
    m, gap = np.nan, 0
    for i, v in enumerate(x):
        if np.isfinite(v):
            if not np.isfinite(m):
                m = v
            else:
                a_old = (1 - alpha) ** (gap + 1)
                m = (a_old * m + alpha * v) / (a_old + alpha)
            gap = 0
            out[i] = m
        else:
            if np.isfinite(m):
                gap += 1
    return out


# ------------------------------------------------------------------------------------------------ panel assembly
@dataclass
class Panel:
    dates: pd.DatetimeIndex
    names: list
    SIGNAL: np.ndarray
    sigma: np.ndarray       # price_vol_USD_ann (vol_abs x mult x sqrt(ppy) x FX)
    ret: np.ndarray         # daily_ret
    gvol: np.ndarray
    contc: np.ndarray       # adjusted close (Panama)
    conto: np.ndarray       # adjusted open
    raw: np.ndarray         # raw close (notional)
    fx: np.ndarray
    has_bar: np.ndarray
    rolled: np.ndarray      # roll-cost day (both legs charged)
    mult: np.ndarray
    cost_side: np.ndarray   # per-side cost per contract in USD (futures) or fraction of notional (frac_cost)
    frac_cost: bool = False
    fin_rate: np.ndarray | None = None    # per-bar financing fraction of notional for longs (ETF rf / crypto funding)
    short_fee: np.ndarray | None = None   # extra per-bar fee for shorts (ETF borrow)
    fin_symmetric: bool = True             # longs pay fin, shorts receive fin (ETF: rf; crypto: funding)
    extras: dict = field(default_factory=dict)


def build_panel(frames: dict, meta: dict, cfg: Cfg, fx: dict | None = None) -> Panel:
    """frames: name -> DataFrame (adj, close, open, carry, roll, rollcost, [cost], [fund], [fin], [short_fee]).
    meta: name -> dict(mult, cost_side, ccy)."""
    names = sorted(frames)
    sigs = {n: instrument_signals(frames[n], cfg) for n in names}
    grid = pd.DatetimeIndex(sorted(set().union(*[set(frames[n].index) for n in names])))
    T, K = len(grid), len(names)
    pos = {d: i for i, d in enumerate(grid)}

    def panel_of(col, src="sig"):
        a = np.full((T, K), np.nan)
        for k, n in enumerate(names):
            s = sigs[n][col] if src == "sig" else frames[n][col]
            idx = np.array([pos[d] for d in s.index])
            a[idx, k] = s.to_numpy(dtype=float)
        return a

    # cross-sectional z of r256 on the union grid (trading_book.cross_sectional_z)
    M = panel_of("r256")
    fin = np.isfinite(M)
    n = fin.sum(axis=1)
    usable = n >= max(XS_MIN_INSTS, 2)
    mean = np.full(T, np.nan)
    std = np.full(T, np.nan)
    with np.errstate(invalid="ignore"):
        Mm = np.where(fin, M, np.nan)
        if usable.any():
            mean[usable] = np.nanmean(Mm[usable], axis=1)
            std[usable] = np.nanstd(Mm[usable], axis=1, ddof=1)
    good = usable & np.isfinite(std) & (std != 0)
    Z = np.full((T, K), np.nan)
    Z[good] = (M[good] - mean[good, None]) / std[good, None]

    sleeve_cols = {"trend": "Trend_sign", "carry": "Carry_sign", "skew": "Skew_sign", "vov": "VoV_sign"}
    use = [s for s in ("trend", "carry", "skew", "vov") if s in cfg.sleeves]
    w = 1.0 / len(use)
    for k, nme in enumerate(names):
        s = sigs[nme]
        rows = np.array([pos[d] for d in s.index])
        xs = Z[rows, k]
        tsn = normalise_signal(s["TS_trend"].to_numpy(), cap=None)
        xsn = normalise_signal(xs, cap=None)
        s["Trend_sign"] = np.clip(0.5 * tsn + 0.5 * xsn, -SIGNAL_CAP, SIGNAL_CAP)
        raw = sum(w * s[sleeve_cols[c]].to_numpy() for c in use)   # NaN propagates (polars null semantics)
        s["Sign_raw"] = raw
    import warnings

    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        means = (np.column_stack([np.nanmean(panel_of(sleeve_cols[c]), axis=1) for c in use])
                 if len(use) > 1 else np.zeros((T, 1)))
        fdm = pooled_fdm(means, len(use))
    for k, nme in enumerate(names):
        s = sigs[nme]
        rows = np.array([pos[d] for d in s.index])
        fn = s["Sign_raw"].to_numpy() * fdm[rows]
        master = normalise_signal(fn)
        sm = ewm_alpha_noadjust_nan(master, 0.5)
        s["SIGNAL"] = np.clip(sm, -SIGNAL_CAP, SIGNAL_CAP)

    SIGNAL = panel_of("SIGNAL")
    ret = panel_of("daily_ret")
    gvol = panel_of("s_g_vol")
    vol_abs = panel_of("daily_vol_abs")
    contc = np.full((T, K), np.nan)
    conto = np.full((T, K), np.nan)
    raw = np.full((T, K), np.nan)
    has_bar = np.zeros((T, K), bool)
    rolled = np.zeros((T, K), bool)
    FX = np.ones((T, K))
    mult = np.array([meta[nm]["mult"] for nm in names], float)
    cost_side = np.zeros((T, K))
    fin_rate = np.zeros((T, K))
    short_fee = np.zeros((T, K))
    frac = any("cost" in frames[nm] for nm in names)
    for k, nm in enumerate(names):
        f = frames[nm]
        idx = np.array([pos[d] for d in f.index])
        contc[idx, k] = f["adj"].to_numpy(float)
        conto[idx, k] = (f["open"] + (f["adj"] - f["close"])).to_numpy(float)
        raw[idx, k] = f["close"].to_numpy(float)
        has_bar[idx, k] = True
        rc = f["rollcost"].to_numpy(bool) if "rollcost" in f else f["roll"].to_numpy(bool)
        rolled[idx, k] = rc
        ccy = meta[nm].get("ccy", "USD")
        if fx is not None and ccy != "USD":
            FX[:, k] = fx[ccy].reindex(grid).ffill().to_numpy(float)
        if frac:
            cost_side[idx, k] = f["cost"].to_numpy(float)
        if "fin" in f:
            fin_rate[idx, k] = f["fin"].to_numpy(float)
        if "short_fee" in f:
            short_fee[idx, k] = f["short_fee"].to_numpy(float)
    if not frac:
        # per-side cost: local-currency tick part x FX + USD commission (meta gives (tick_local, comm_usd))
        cs = np.zeros((T, K))
        for k, nm in enumerate(names):
            tl, cu = meta[nm]["cost_side"]
            cs[:, k] = tl * np.where(np.isfinite(FX[:, k]), FX[:, k], np.nan) + cu
        cost_side = cs
    sigma = vol_abs * mult[None, :] * np.sqrt(cfg.ppy) * FX
    if cfg.long_only:
        SIGNAL = np.where(np.isfinite(SIGNAL), SIGNAL_PHI, np.nan)
    return Panel(grid, names, SIGNAL, sigma, ret, gvol, contc, conto, raw, FX, has_bar, rolled, mult, cost_side, frac,
                 fin_rate, short_fee, extras={"fdm": fdm, "sigs": sigs})


# ------------------------------------------------------------------------------------------------ portfolio (ported)
def _ffill(a: np.ndarray) -> np.ndarray:
    m = np.isfinite(a)
    idx = np.where(m, np.arange(a.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return a[idx, np.arange(a.shape[1])[None, :]]


def ewm_corr_sum(X: np.ndarray, active: np.ndarray, span: float, min_periods: int, chunk: int = 8):
    """portfolio.ewm_corr_sum: w'Cw for equal weights over the active set."""
    from scipy.signal import lfilter

    T, K = X.shape
    decay = 1.0 - 2.0 / (span + 1.0)
    mask = np.isfinite(X)
    vals = np.where(mask, X, 0.0)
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
    var = np.where(np.cumsum(mf, axis=0) >= max(min_periods, 1), var, np.nan)
    sd = np.sqrt(np.clip(var, 0.0, None))
    ok = np.isfinite(sd) & (sd > 0)
    act = active & ok
    n_act = act.sum(axis=1).astype(np.float64)
    pair_sum = np.zeros(T)
    iu, ju = np.triu_indices(K, k=1)
    for s in range(0, len(iu), chunk):
        i, j = iu[s:s + chunk], ju[s:s + chunk]
        both = mf[:, i] * mf[:, j]
        xi, xj = vals[:, i] * both, vals[:, j] * both
        b_sw, b_sw2 = acc(both, decay), acc(both, decay * decay)
        b_sx, b_sy, b_sxy = acc(xi, decay), acc(xj, decay), acc(xi * xj, decay)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = b_sxy / b_sw - (b_sx / b_sw) * (b_sy / b_sw)
            den = b_sw * b_sw - b_sw2
            cov = np.where(den > 0, cov * (b_sw * b_sw) / den, np.nan)
            corr = cov / (sd[:, i] * sd[:, j])
        corr = np.where(np.cumsum(both, axis=0) >= max(min_periods, 1), corr, np.nan)
        corr = np.clip(corr, -1.0, 1.0)
        live = act[:, i] & act[:, j]
        pair_sum += np.where(live, np.where(np.isfinite(corr), corr, 1.0), 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        wcw = (n_act + 2.0 * pair_sum) / (n_act * n_act)
    wcw = np.where(n_act > 0, wcw, np.nan)
    return wcw, n_act, act


def simulate(P: Panel, cfg: Cfg, rf_next: np.ndarray | None = None, cost_mult: float = 1.0) -> dict:
    """portfolio.simulate (compounding NAV). Returns daily series and per-instrument P&L."""
    T, K = P.SIGNAL.shape
    seen = np.cumsum(np.isfinite(P.contc), axis=0)
    after = np.array([str(d.date()) >= cfg.start_date for d in P.dates])[:, None]
    tradable = (seen >= cfg.min_sessions) & after
    sizeable = np.isfinite(P.SIGNAL) & np.isfinite(P.sigma) & (P.sigma > 0) & np.isfinite(P.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    hb = P.has_bar
    last_bar = np.where(hb.any(axis=0), hb.shape[0] - 1 - np.argmax(hb[::-1], axis=0), -1)
    alive = np.arange(T)[:, None] <= last_bar[None, :]
    in_uni = tradable & began & alive
    wcw, n_act, uni = ewm_corr_sum(P.ret, in_uni, IDM_CORR_SPAN, IDM_MIN_PERIODS)
    act = uni & sizeable
    idm = np.ones_like(wcw)
    g = np.isfinite(wcw) & (wcw > IDM_VAR_FLOOR)
    idm[g] = np.minimum(IDM_CAP, 1.0 / np.sqrt(wcw[g]))
    gvol = np.where(np.isfinite(P.gvol), P.gvol, 1.0) if cfg.use_gvol else np.ones((T, K))
    w = np.where(n_act > 0, 1.0 / np.maximum(n_act, 1), 0.0)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (np.where(act, P.SIGNAL, 0.0) / SIGNAL_PHI) * (cfg.tau * w * idm[:, None]) / np.where(P.sigma > 0, P.sigma, np.nan)
        k = k * gvol
    k = np.where(np.isfinite(k) & act, k, 0.0)
    if cfg.long_only:
        k = np.abs(k)

    C, O = _ffill(P.contc), _ffill(P.conto)
    gapP = np.zeros_like(C)
    gapP[1:] = O[1:] - C[:-1]
    dayP = C - O
    if cfg.exec_mode == "close":
        gapP[1:] = C[1:] - C[:-1]
        dayP = np.zeros_like(C)
    gapP = np.where(hb, np.nan_to_num(gapP), 0.0)
    dayP = np.where(hb, np.nan_to_num(dayP), 0.0)
    fx = _ffill(P.fx)
    px = _ffill(P.raw)
    ps = P.mult

    nav = np.full(T, np.nan)
    pnl = np.zeros(T)
    cost = np.zeros(T)
    fin = np.zeros(T)
    interest = np.zeros(T)
    inst_pnl = np.zeros((T, K))
    inst_gross = np.zeros((T, K))
    Npos = np.zeros((T, K))
    cum = np.zeros((T + 1, K))
    gdd_arr = np.ones((T, K))
    gapN = np.zeros((T, K))
    own_last = np.zeros(K)
    own_prev = np.zeros(K)
    cost_pending = np.zeros(K)
    prev = np.zeros(K)
    rf = np.zeros(T) if rf_next is None else rf_next
    E = cfg.nav0
    traded_notional = np.zeros(T)
    for t in range(T):
        nav[t] = E
        if cfg.use_gdd and t >= 2:
            lo = max(0, t - 1 - GDD_LOOKBACK)
            span = (cum[t - 1] - cum[lo]) if (t - 1 - lo) == GDD_LOOKBACK else np.zeros(K)
            den = E * w[t, 0] * idm[t]
            dd = np.divide(span, den, out=np.zeros(K), where=np.isfinite(den) & (den > 0))
            gdd_arr[t] = 1.0 - (1.0 - GDD_FLOOR) / (1.0 + np.exp(-GDD_STEEPNESS * (GDD_THRESHOLD - dd)))
        if E > 0:
            want = E * k[t] * gdd_arr[t]
            if cfg.integer:
                want = np.trunc(want)
            if cfg.use_buffer:
                want = np.where(np.abs(want - prev) > BUFFER * np.abs(prev), want, prev)
            N = np.where(act[t], want, prev)
            traded = np.where(P.rolled[t] & P.has_bar[t], np.abs(prev) + np.abs(N), np.abs(N - prev))
            if P.frac_cost:
                c_t = traded * px[t] * ps * fx[t] * P.cost_side[t] * cost_mult
            else:
                c_t = traded * P.cost_side[t] * cost_mult
            c_t = np.where(np.isfinite(c_t), c_t, 0.0)
            traded_notional[t] = float(np.nansum(np.abs(N - prev) * px[t] * ps * fx[t]))
            Npos[t] = N
            prev = N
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
            interest[t + 1] = E * rf[t]
            gi = (gapN[t + 1] * gapP[t + 1] + Npos[t] * dayP[t + 1]) * ps * fx[t + 1]
            gi = np.where(np.isfinite(gi), gi, 0.0)
            # financing: ETF excess-return convention (longs pay rf, shorts earn rf - borrow) / crypto funding (long pays)
            if P.fin_rate is not None:
                notional = Npos[t] * px[t] * ps * fx[t]
                fr = P.fin_rate[t + 1] * hb[t + 1]
                fz = -(notional * fr) - np.where(notional < 0, np.abs(notional) * P.short_fee[t + 1] * hb[t + 1], 0.0)
                fz = np.where(np.isfinite(fz), fz, 0.0)
            else:
                fz = np.zeros(K)
            cum[t + 1] = cum[t] + gi
            inst_pnl[t + 1] = gi + fz - fill
            inst_gross[t + 1] = gi
            pnl[t + 1] = float(gi.sum())
            fin[t + 1] = float(fz.sum())
            E = E + pnl[t + 1] + fin[t + 1] - cost[t + 1] + interest[t + 1]
    base = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] + fin[1:] - cost[1:]) / base
    gross = np.zeros(T)
    gross[1:] = (pnl[1:] + fin[1:]) / base
    total = np.zeros(T)
    total[1:] = (pnl[1:] + fin[1:] - cost[1:] + interest[1:]) / base
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    return {"dates": P.dates, "net": net, "gross": gross, "total": total, "nav": nav, "pnl": pnl, "cost": cost,
            "interest": interest, "idm": idm, "n_act": n_act, "N": Npos, "inst_pnl": inst_pnl, "inst_gross": inst_gross, "t0": t0,
            "gdd": gdd_arr, "traded_notional": traded_notional, "names": P.names,
            "gross_notional": np.nansum(np.abs(Npos) * px * ps * fx, axis=1)}


def rf_accrual(dates: pd.DatetimeIndex, irx: pd.Series) -> np.ndarray:
    """trading_book.build_irx: bond-equivalent T-bill accrual from session t to t+1 (calendar days)."""
    d = irx.reindex(dates, method="ffill").fillna(0.0).to_numpy()
    rf_day = d / (360.0 - d * 91)
    cal = np.zeros(len(dates))
    cal[:-1] = (dates[1:] - dates[:-1]).days
    return rf_day * cal


def with_cfg(cfg: Cfg, **kw) -> Cfg:
    return replace(cfg, **kw)
