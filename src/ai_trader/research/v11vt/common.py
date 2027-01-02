"""V11VT common layer (IDEATION-25 2027-01-02d, programme 1; spec research/ideation/2027-01-02d_candidates.md section 6 items 1, 4,
13 and section 7 rows 1-2).

Questions (on V11's frozen engine, v11u.fastv11 on the official 46 markets, V11U's OFFICIAL run, base costs):
  * AUD-V11-VOLCAL: VR5 = Var(W-FRI week sums of the net daily book return) / (mean sessions per week x Var(daily)) > 1 beyond
    the widest null line (the book's weekly risk exceeds what its daily-sampled risk implies; asynchronous closes);
  * OSA-V11-IDMWK: an ex-ante book variance from weekly (W-FRI week-sum) correlations forecasts the realised variance of the next
    13 weeks' weekly returns better (QLIKE) than the same positions' variance from the engine's daily EWM correlations;
  * OVL-V11-WKVT: V11 sized with an IDM on weekly correlations (tau re-fitted on P1 to V11's weekly-sampled vol) has a smaller
    worst-5 % week loss (CVaR5 of weekly returns) than V11.

Constructions fixed in the premise (before any outcome):
  * engine: v11hrp.common.setup (fastv11.precompute on U47 with the official 46 in every year), fastv11.signals; `simulate_x` is a
    line-by-line copy of fastv11.simulate (class_eq False) that also returns positions, NAV and the IDM, and accepts an IDM series
    override and a tau multiplier (with neither it equals fastv11.simulate: premise check);
  * weeks: W-FRI periods of the union grid's session dates (the engine's grid); a week's return is the sum of its sessions' net
    daily returns; VR_q uses non-overlapping blocks of q / 5 weeks and the week's own session count (holiday weeks);
  * zones: non-North-American closes = HSI, YAP4 (Asia; cash-index proxies) and FESX9, FDAX9, LFT9 (Europe; cash-index proxies);
    everything else closes in the US session (SXF in Toronto; NIY is the CME-settled NIY=F future: the ideation counted it as
    Asian, D-ASYNC-MAP found its daily-vs-weekly gap with ES at -0.02 and clustered it with the US equities, so the premise moved
    it to the US zone before registration);
  * weekly correlation matrices: v11hrp.common.trailing_corr(kind 'weekly') at each W-FRI week's last session t (252 sessions,
    pairwise complete, < 40 common weeks -> the engine's EWM correlation at t, PSD-clipped), held from t until the next week end.

Segments: IS 2010-01-01 .. 2026-06-30 (P1 2010-18, P2 2019-22, P3 2023-26H1); HO 2026-07-01 .. 2026-12-22 (the frozen panel end).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "v11vt"
CAP = OUT / "append"
SCR = Path(os.environ.get("V11VT_SCRATCH") or (Path(tempfile.gettempdir()) / "v11vt_scratch"))
VERSION = "v11vt.v1"
PROGRAMME = "V11VT"
SEED = 20270102
SQ = math.sqrt(252.0)
IS0 = pd.Timestamp("2010-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PRE0, PRE1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")
PERIODS = {"P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
ASIA = ("HSI", "YAP4")                         # NIY (NIY=F, CME-settled) closes in the US session: premise fix (D-ASYNC-MAP)
EUROPE = ("FESX9", "FDAX9", "LFT9")
NONNA = ASIA + EUROPE
US_EQ = ("ES", "NQ", "RTY", "SXF")
RB1_IS_SHARPE = 0.566                          # V11U OFFICIAL 2005-01-04 .. 2026-06-30
RB1_V11_2010 = 0.379                           # V11HRP premise: V11 net Sharpe IS 2010-26H1
RB1_V11_VOL = 0.126                            # V11HRP run: V11 realised vol IS 12.6 %
RB1_SHA16 = "1392e4c88ee00ff1"                 # V11HRP registration: the official stream's sha256[:16]
BOOT_BLOCK_D = 20.0                            # stationary bootstrap mean block (sessions) for daily books
BOOT_BLOCK_W = 13.0                            # ... (weeks) for paired weekly streams
N_BOOT = 2000
H_WEEKS = 13                                   # OSA-V11-IDMWK target horizon (weeks)
NW_LAG_W = 13
HAIRCUT = 0.5                                  # DCHK22
FAM_V11 = "V11U"                               # registry label (ledger: TREND)
FAM_AUD = "DESKAUD"                            # registry label (ledger: FORECAST)
IDS = ("D-V11VT-P", "D-ASYNC-MAP", "AUD-V11-VOLCAL", "OSA-V11-IDMWK", "OVL-V11-WKVT", "AUD-V11-VOLCAL-L")
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/v11vt" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/v11vt/ or the scratch dir)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def q(a, p) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


# ============================================================================ engine
def base():
    """(pre, M, SIG): V11HRP's setup (V11U's OFFICIAL engine inputs) and V11's signals."""
    from ai_trader.research.v11hrp import common as H

    pre, M = H.setup()
    return pre, M, F.signals(pre, M)


def engine_idm(pre: F.Pre, M: np.ndarray, SIG: np.ndarray, corr_pairs: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(idm, wcopy, uni) exactly as fastv11.simulate (1/n budgets), with an optional (T, P) correlation override."""
    E = F.E
    T, K = SIG.shape
    U = M > 0
    sizeable = np.isfinite(SIG) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    uni = pre.tradable & began & pre.alive & U & pre.ok
    cf = np.where(uni, M, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    wcopy = np.where(uni, (1.0 / np.maximum(n_act, 1))[:, None], 0.0)
    Wt = wcopy * cf
    cp = pre.corr if corr_pairs is None else corr_pairs
    wcw = (Wt * Wt).sum(axis=1) + 2.0 * (Wt[:, pre.iu] * Wt[:, pre.ju] * cp).sum(axis=1)
    wcw = np.where(n_act > 0, wcw, np.nan)
    idm = np.ones(T)
    g = np.isfinite(wcw) & (wcw > E.IDM_VAR_FLOOR)
    idm[g] = np.minimum(E.IDM_CAP, 1.0 / np.sqrt(wcw[g]))
    return idm, wcopy, uni


def simulate_x(pre: F.Pre, M: np.ndarray, SIG: np.ndarray, idm: np.ndarray | None = None, tau_mult: float = 1.0,
               keep_inst: bool = False) -> dict:
    """fastv11.simulate (class_eq False) line for line; idm (T,) overrides the engine's IDM, tau_mult scales tau. Returns net
    (Series, from the first held session + 1), N (T, K), nav (T,), idm, and inst (per-market net P&L / prior NAV) if asked."""
    E = F.E
    cfg = pre.cfg
    T, K = SIG.shape
    U = M > 0
    idm0, wcopy, uni = engine_idm(pre, M, SIG)
    idm = idm0 if idm is None else np.asarray(idm, float)
    sizeable = np.isfinite(SIG) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    act = uni & sizeable
    gvol = np.where(np.isfinite(pre.gvol), pre.gvol, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (np.where(act, SIG, 0.0) / E.SIGNAL_PHI) * (cfg.tau * tau_mult * wcopy * idm[:, None]) / np.where(pre.sigma > 0, pre.sigma, np.nan)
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
    Cm = M.astype(np.float64)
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
            qq = np.where(act[t], want, np.where(U[t], qprev, 0.0))
            N = Cm[t] * qq
            traded = np.where(pre.rolled[t] & hb[t], np.abs(Nprev) + np.abs(N), np.abs(N - Nprev))
            c_t = traded * pre.cost_side[t]
            c_t = np.where(np.isfinite(c_t), c_t, 0.0)
            Npos[t] = N
            qprev = qq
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
    base_ = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] - cost[1:]) / base_
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    out = {"net": pd.Series(net, index=pre.dates).iloc[t0:], "N": Npos, "nav": nav, "idm": idm, "t0": t0}
    if keep_inst:
        out["inst"] = pd.DataFrame(inst, index=pre.dates, columns=pre.names).div(pd.Series(nav, index=pre.dates).shift(1), axis=0).iloc[t0:]
    return out


# ============================================================================ cells, weeks, variance ratios
def cell_mask(idx: pd.DatetimeIndex, cell: str, end: pd.Timestamp | None = None) -> np.ndarray:
    if cell == "IS":
        a, b = IS0, IS1
    elif cell == "HO":
        a, b = CUT, (end or pd.Timestamp("2100-01-01"))
    elif cell == "PRE":
        a, b = PRE0, PRE1
    else:
        a, b = PERIODS[cell]
    return np.asarray((idx >= a) & (idx <= b))


def week_starts(idx: pd.DatetimeIndex) -> np.ndarray:
    """Start positions of the W-FRI weeks of a sorted session index."""
    wk = idx.to_period("W-FRI").asi8
    return np.r_[0, np.flatnonzero(np.diff(wk) != 0) + 1]


def vr_mat(X: np.ndarray, starts: np.ndarray, qw: int = 1) -> np.ndarray:
    """VR for each row of X (B, n) on the given week structure: blocks of qw consecutive weeks (non-overlapping; a trailing
    partial block is dropped); VR = sum_b (S_b - n_b mu)^2 / (nb - 1) / (mean(n_b) var(x)), var with ddof 1."""
    X = np.atleast_2d(np.asarray(X, float))
    n = X.shape[1]
    nblk = len(starts) // qw
    st = starts[0: nblk * qw: qw]
    last = int(starts[nblk * qw]) if nblk * qw < len(starts) else n
    cnt = np.diff(np.r_[st, last]).astype(float)
    S = np.add.reduceat(X[:, :last], st, axis=1)
    mu = X.mean(axis=1, keepdims=True)
    var = X.var(axis=1, ddof=1)
    dev = S - cnt[None, :] * mu
    vw = (dev * dev).sum(axis=1) / max(nblk - 1, 1)
    return vw / (cnt.mean() * var)


def vr_series(x: pd.Series, qw: int = 1) -> float:
    x = x.dropna()
    return float(vr_mat(x.to_numpy()[None, :], week_starts(x.index), qw)[0])


def vr_cells(x: pd.Series, qw: int = 1, end: pd.Timestamp | None = None, cells=CELLS) -> dict:
    x = x.dropna()
    return {c: vr_series(x[cell_mask(x.index, c, end)], qw) for c in cells}


def lo_mackinlay_z(x: np.ndarray, qd: int = 5) -> float:
    """Lo-MacKinlay heteroskedasticity-robust z*(q) on overlapping q-sums (diagnostic only, never the rule)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    mu = x.mean()
    e = x - mu
    s1 = e @ e / (n - 1)
    cs = np.r_[0.0, np.cumsum(x)]
    sq = cs[qd:] - cs[:-qd] - qd * mu
    m = qd * (n - qd + 1) * (1 - qd / n)
    vr = (sq @ sq / m) / s1
    den = (e @ e) ** 2
    theta = 0.0
    for j in range(1, qd):
        dj = (e[j:] ** 2 @ e[:-j] ** 2) / den
        theta += (2 * (qd - j) / qd) ** 2 * dj
    return float((vr - 1) / math.sqrt(theta))


def sb_index(n: int, B: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap index (B, n), mean block `block`, circular."""
    p = 1.0 / block
    idx = np.empty((B, n), np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    fresh = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def boot_vr_centred(x: pd.Series, B: int, rng, qw: int = 1, block: float = BOOT_BLOCK_D) -> np.ndarray:
    """Family (i): stationary block bootstrap of the daily series (mean block 20 sessions) on the real week structure, centred on
    a planted VR of 1: VR_b - VR_hat + 1."""
    x = x.dropna()
    a = x.to_numpy()
    st = week_starts(x.index)
    v0 = float(vr_mat(a[None, :], st, qw)[0])
    out = []
    for lo in range(0, B, 250):
        ix = sb_index(len(a), min(250, B - lo), block, rng)
        out.append(vr_mat(a[ix], st, qw))
    return np.concatenate(out) - v0 + 1.0


# ============================================================================ lag-destroyed worlds (family ii)
def _acc(a, d):
    from scipy.signal import lfilter

    return lfilter([1.0], [1.0, -d], a, axis=0)


def ewm_sd(ret: np.ndarray) -> np.ndarray:
    """fastv11.precompute's EWM sd of daily returns (span 512, min 256)."""
    E = F.E
    decay = 1.0 - 2.0 / (E.IDM_CORR_SPAN + 1.0)
    mask = np.isfinite(ret)
    vals = np.where(mask, ret, 0.0)
    mf = mask.astype(np.float64)
    sw, sw2 = _acc(mf, decay), _acc(mf, decay * decay)
    sx, sxx = _acc(vals * mf, decay), _acc(vals * vals * mf, decay)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = sx / sw
        var = sxx / sw - m * m
        den = sw * sw - sw2
        var = np.where(den > 0, var * (sw * sw) / den, np.nan)
    var = np.where(np.cumsum(mf, axis=0) >= max(E.IDM_MIN_PERIODS, 1), var, np.nan)
    return np.sqrt(np.clip(var, 0.0, None))


def ewm_corr_pairs(ret: np.ndarray, sd: np.ndarray, iu: np.ndarray, ju: np.ndarray) -> np.ndarray:
    """fastv11.precompute's pairwise EWM correlations (NaN -> 1) for the given pairs."""
    E = F.E
    decay = 1.0 - 2.0 / (E.IDM_CORR_SPAN + 1.0)
    mask = np.isfinite(ret)
    vals = np.where(mask, ret, 0.0)
    mf = mask.astype(np.float64)
    out = np.empty((ret.shape[0], len(iu)))
    for s in range(0, len(iu), 8):
        i, j = iu[s:s + 8], ju[s:s + 8]
        both = mf[:, i] * mf[:, j]
        xi, xj = vals[:, i] * both, vals[:, j] * both
        b_sw, b_sw2 = _acc(both, decay), _acc(both, decay * decay)
        b_sx, b_sy, b_sxy = _acc(xi, decay), _acc(xj, decay), _acc(xi * xj, decay)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = b_sxy / b_sw - (b_sx / b_sw) * (b_sy / b_sw)
            dd = b_sw * b_sw - b_sw2
            cov = np.where(dd > 0, cov * (b_sw * b_sw) / dd, np.nan)
            c = cov / (sd[:, i] * sd[:, j])
        c = np.where(np.cumsum(both, axis=0) >= max(E.IDM_MIN_PERIODS, 1), c, np.nan)
        c = np.clip(c, -1.0, 1.0)
        out[:, s:s + 8] = np.where(np.isfinite(c), c, 1.0)
    return out


def rotate_pre(pre: F.Pre, lags: dict[int, int], plant: dict | None = None) -> F.Pre:
    """A copy of pre where each market k in `lags` has its own-row series circularly shifted by lags[k] rows of its own calendar:
    the normalised TS signal, the 256-day return, daily returns, the vol gate, the price-vol part of sigma (FX stays on its date),
    roll-cost flags and the open / close price moves (prices rebuilt from the rotated moves, anchored at the first open). The
    market keeps its own dynamics and its own calendar; its alignment with every other market is destroyed. EWM sd / ok and every
    correlation pair that involves a rotated market are recomputed with the engine's formula."""
    import copy

    p = copy.copy(pre)
    for nm in ("tsn", "M", "ret", "gvol", "sigma", "contc", "conto", "rolled", "ok", "corr"):
        v = getattr(pre, nm)
        setattr(p, nm, list(v) if isinstance(v, list) else v.copy())
    for k, L in lags.items():
        r = pre.rows[k]
        p.tsn[k] = np.roll(pre.tsn[k], L)
        for nm in ("M", "ret", "gvol", "rolled"):
            a = getattr(p, nm)
            a[r, k] = np.roll(getattr(pre, nm)[r, k], L)
        fxk = pre.fx[r, k]
        p.sigma[r, k] = np.roll(pre.sigma[r, k] / fxk, L) * fxk
        c = pre.contc[r, k]
        o = pre.conto[r, k]
        gap = np.r_[0.0, o[1:] - c[:-1]]
        day = c - o
        gap = np.roll(np.nan_to_num(gap), L)
        day = np.roll(np.nan_to_num(day), L)
        gap[0] = 0.0
        o0 = o[0] if np.isfinite(o[0]) else c[0]
        cn = o0 + np.cumsum(gap + day)
        p.contc[r, k] = cn
        p.conto[r, k] = cn - day
    sd = ewm_sd(p.ret)
    ks = np.array(sorted(lags))
    p.ok = pre.ok.copy()
    p.ok[:, ks] = (np.isfinite(sd) & (sd > 0))[:, ks]
    sel = np.flatnonzero(np.isin(pre.iu, ks) | np.isin(pre.ju, ks))
    p.corr[:, sel] = ewm_corr_pairs(p.ret, sd, pre.iu[sel], pre.ju[sel])
    return p


def draw_lags(pre: F.Pre, ks: list[int], rng, min_lag: int = 252) -> dict[int, int]:
    out = {}
    for k in ks:
        m = len(pre.rows[k])
        out[k] = int(rng.integers(min_lag, m - min_lag))
    return out


# ============================================================================ AAFT (family iii)
def aaft_rows(x: np.ndarray, B: int, rng) -> np.ndarray:
    """B univariate AAFT surrogates of x (real marginal; real amplitude spectrum of the Gaussianised series; independent phases)."""
    from scipy.stats import norm

    n = len(x)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ranks = np.empty(n, np.int64)
    ranks[order] = np.arange(n)
    g = norm.ppf((np.arange(1, n + 1)) / (n + 1))
    y = g[ranks]
    F_ = np.fft.rfft(y)
    amp = np.abs(F_)
    ph = rng.uniform(0, 2 * np.pi, (B, len(F_)))
    ph[:, 0] = 0.0
    if n % 2 == 0:
        ph[:, -1] = 0.0
    ys = np.fft.irfft(amp[None, :] * np.exp(1j * ph), n=n, axis=1)
    rk = np.argsort(np.argsort(ys, axis=1, kind="stable"), axis=1, kind="stable")
    return xs[rk]


def aaft_book(inst: pd.DataFrame, B: int, rng) -> np.ndarray:
    """(B, n) book surrogates: each market's daily P&L (from its first non-zero day) AAFT-surrogated with independent phases,
    summed across markets (real marginal and spectrum of each market; no cross-market lag or contemporaneous structure)."""
    X = inst.fillna(0.0).to_numpy()
    n = X.shape[0]
    out = np.zeros((B, n))
    for k in range(X.shape[1]):
        nz = np.flatnonzero(X[:, k] != 0)
        if len(nz) < 300:
            out[:, nz] += X[nz, k][None, :]
            continue
        a = nz[0]
        out[:, a:] += aaft_rows(X[a:, k], B, rng)
    return out


# ============================================================================ weekly correlations, ex-ante variances
def week_end_rows(dates: pd.DatetimeIndex) -> np.ndarray:
    st = week_starts(dates)
    return np.r_[st[1:] - 1, len(dates) - 1]


def weekly_mats(pre: F.Pre, uni: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(len(rows), K, K) weekly correlation matrices (v11hrp.common.trailing_corr 'weekly' on the engine's universe at each row;
    NaN outside it)."""
    from ai_trader.research.v11hrp import common as H

    K = len(pre.names)
    out = np.full((len(rows), K, K), np.nan)
    for i, t in enumerate(rows):
        cols = np.flatnonzero(uni[t])
        if len(cols) < 2:
            continue
        R = H.trailing_corr(pre, int(t), cols, "weekly")
        out[i][np.ix_(cols, cols)] = R
    return out


def pairs_of(mats: np.ndarray, iu: np.ndarray, ju: np.ndarray) -> np.ndarray:
    return mats[:, iu, ju]


def shift_map(n: int, pool: np.ndarray, s: int) -> np.ndarray:
    """Source index per week: identity outside `pool`; inside it, circularly shifted by s positions within the pool."""
    m = np.arange(n)
    m[pool] = pool[(np.arange(len(pool)) + s) % len(pool)]
    return m


def held_pairs(T: int, rows: np.ndarray, wp: np.ndarray, fallback: np.ndarray, src_map: np.ndarray | None = None) -> np.ndarray:
    """(T, P) correlation pairs per session: the matrix of the latest week end <= t (optionally taken from week src_map[i]), NaN
    entries (markets outside that week's universe, or before the first week end) -> the engine's EWM pair at t."""
    i = np.searchsorted(rows, np.arange(T), side="right") - 1
    src = np.where(i >= 0, (src_map[np.maximum(i, 0)] if src_map is not None else np.maximum(i, 0)), -1)
    out = np.where((src >= 0)[:, None], wp[np.maximum(src, 0)], np.nan)
    return np.where(np.isfinite(out), out, fallback)


def exante_var(pre: F.Pre, N: np.ndarray, nav: np.ndarray, t: int, R: np.ndarray) -> float:
    """Daily book variance forecast at t: x' R x / ppy with x = N sigma / NAV (annual vol fractions)."""
    x = N[t] * pre.sigma[t] / nav[t]
    a = np.flatnonzero(np.isfinite(x) & (x != 0))
    if len(a) == 0:
        return float("nan")
    xa = x[a]
    Ra = R[np.ix_(a, a)]
    return float(xa @ Ra @ xa / pre.cfg.ppy)


def mat_from_pairs(K: int, iu: np.ndarray, ju: np.ndarray, p: np.ndarray) -> np.ndarray:
    R = np.eye(K)
    R[iu, ju] = p
    R[ju, iu] = p
    return R


def psd(R: np.ndarray) -> np.ndarray:
    from ai_trader.research import trb_core as TB

    return TB.shrink_psd(R, delta=0.0, floor=1e-6)


def qlike(h: np.ndarray, rv: np.ndarray) -> np.ndarray:
    r = rv / h
    return r - np.log(r) - 1.0


def nw_t(x: np.ndarray, lag: int = NW_LAG_W) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or x.std() == 0:
        return float("nan")
    e = x - x.mean()
    s = e @ e / n
    for j in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n
    return float(x.mean() / math.sqrt(max(s, 1e-300) / n))


def weekly(x: pd.Series) -> tuple[pd.Series, pd.Series]:
    g = x.groupby(x.index.to_period("W-FRI"))
    return g.sum(), g.count()


def cvar5_loss(w: np.ndarray) -> float:
    """Mean loss of the worst ceil(5 %) weeks (positive = loss)."""
    w = np.asarray(w, float)
    w = np.sort(w[np.isfinite(w)])
    k = max(1, int(np.ceil(0.05 * len(w))))
    return float(-w[:k].mean())


# ============================================================================ bookkeeping (captured appends)
def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.record(hid, segment, verdict, metrics, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    from ai_trader.research.bystream import common as BS

    root = SCR / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(BS.origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
