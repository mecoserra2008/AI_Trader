"""FUTPC common layer (IDEATION-25 2027-01-02d, programme 5; spec research/ideation/2027-01-02d_candidates.md section 6 items 6
(MEC-FUT-PCTSM) and 9 (DIR-FUT-PCTREND), section 7 row 7 (D-FUTPC-P), section 1 PS-1(d) / RB-1 rows).

Questions (V11's panel: the official 46 markets of the frozen TRENDSR futures panel via v11hrp.common.setup / fastv11.precompute):
  * MEC-FUT-PCTSM: is the 52-week time-series-momentum coefficient (sign regressor, next week's vol-standardised return) larger on
    average over the five point-in-time principal-component portfolios than over the 46 markets?
  * DIR-FUT-PCTREND: does V11's trend rule (the three EWMAC speeds, V11's forecast scaling, cap and smoothing; TS half only) on the
    five PC portfolios, traded through the markets at the engine's costs, earn net of costs beyond random-rotation and bootstrap lines?

Constructions (fixed in the premise, before any outcome):
  * weekly panel: futhz.common.weekly_panel (frozen; W-FRI weeks, z = weekly log return / (the engine's daily vol in return units at
    the previous week end x sqrt 5), clipped at +-10); the 52-week sign regressor and the target exactly as futhz (COVER 0.8);
  * refits: at each week end w >= 51 whose following week ends in a new calendar month (about the month's first session); the
    correlation matrix of z over weeks w-51 .. w (52 weeks = 252 sessions) of the live official markets (finite z in >= 42 of the 52
    weeks and in week w or w-1; missing weeks filled with the market's window mean); eigenvectors by eigh, top k = 5;
  * PC portfolios (current loadings): for every week w' from a refit up to the next, the regressor is sign(sum over t = w'-51 .. w'
    of v_j' z_t) (the current portfolio's own past 52 weeks, z NaN -> 0) and the target is v_j' z_{w'+1} / s_j, s_j = the sd of
    v_j' z_t over the refit window (known at the refit). sign(past) x future is invariant to v -> -v, so eigenvector sign flips
    cannot create trend or reversal in the statistic; order is matched to the previous refit by absolute cosine (Hungarian) for the
    per-PC reporting only;
  * D-FUTPC-P: the spec's literal chained series (loadings held for the month, signs fixed by the largest loading) is measured for
    its sign flips (cos < 0 with the matched previous PC) and the share of 52-week windows that contain a flip;
  * statistic: per series, the OLS slope with intercept (series fixed effect) of target on regressor within a cell; PCavg = mean over
    the five PC slots; MKTavg = mean over markets with >= MIN_N paired weeks in the cell; D = PCavg - MKTavg.

Segments: IS 2010-01-01 .. 2026-06-30 (P1 2010-18, P2 2019-22, P3 2023-26H1); HO 2026-07-01 .. 2026-12-22; 2005-09 an arm. Rows
belong to a cell by the target week's last session.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import common as VC

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "futpc"
CAP = OUT / "append"
SCR = Path(os.environ.get("FUTPC_SCRATCH") or (Path(os.environ.get("TEMP", "/tmp")) / "futpc_scratch"))
VERSION = "futpc.v1"
PROGRAMME = "FUTPC"
SEED = 20270105
IS0, IS1, CUT = FH.IS0, FH.IS1, FH.CUT
PERIODS = FH.PERIODS
PER = ("P1", "P2", "P3")
CELLS = ("IS", "P1", "P2", "P3", "HO", "PRE")
K = 5
WIN = 52
MIN_LIVE_W = 42
MIN_N = 26
MIN_N_HO = 20
LAG = 52
BLOCK_W = 13
MIN_SHIFT_W = 52
N_BOOT = 2000
HAIRCUT = 0.5
TAU = 0.20
LEV_CAP = 4.0
BLOCK_D = 20                                        # daily bootstrap mean block (ideation TW-1)
VOL_LOOK_D = 252
VOL_MIN_D = 126
SPEEDS = ((16, 64), (32, 128), (64, 256))
NORM_W = 256
BACK = 2 * NORM_W + 24                              # backcast sessions for the two 256-session normalisations and the smoother
RB1_IS_SHARPE, RB1_V11_2010, RB1_V11_VOL, RB1_SHA16 = 0.566, 0.379, 0.126, "1392e4c88ee00ff1"
FAM = "V11U"
FAM_D = "DESKAUD"
IDS = ("D-FUTPC-P", "MEC-FUT-PCTSM", "DIR-FUT-PCTREND", "MEC-FUT-PCTSM-L", "DIR-FUT-PCTREND-L")
PRIOR = {"MEC-FUT-PCTSM": 0.200, "DIR-FUT-PCTREND": 0.030}

log = FH.log
jsonable = FH.jsonable
q = FH.q
sharpe_d = FH.sharpe_d
in_cell = FH.in_cell
sb_index = FH.sb_index
counts_from_index = FH.counts_from_index
sign_signs = FH.sign_signs


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/futpc" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/futpc/ or the scratch dir)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ============================================================================ refits and loadings
def refit_weeks(dates: pd.DatetimeIndex, win: int = WIN) -> np.ndarray:
    """Week ends w >= win-1 whose following week ends in a new calendar month."""
    m = dates.year * 12 + dates.month
    w = np.flatnonzero(np.r_[m[1:] != m[:-1], False])
    return w[w >= win - 1]


def live_at(Z: np.ndarray, w: int, win: int = WIN, min_w: int = MIN_LIVE_W) -> np.ndarray:
    fin = np.isfinite(Z[w - win + 1:w + 1])
    recent = np.isfinite(Z[w]) | np.isfinite(Z[w - 1])
    return np.flatnonzero((fin.sum(0) >= min_w) & recent)


def corr_window(Z: np.ndarray, w: int, live: np.ndarray, win: int = WIN) -> np.ndarray:
    X = Z[w - win + 1:w + 1][:, live].copy()
    mu = np.nanmean(X, axis=0)
    X = np.where(np.isfinite(X), X, mu[None, :])
    return np.corrcoef(X, rowvar=False)


def eig_desc(Cm: np.ndarray):
    lam, V = np.linalg.eigh(Cm)
    o = np.argsort(lam)[::-1]
    return lam[o], V[:, o]


def largest_sign(V: np.ndarray) -> np.ndarray:
    """The ideation's convention: each vector's largest-|loading| entry positive."""
    i = np.argmax(np.abs(V), axis=0)
    s = np.sign(V[i, np.arange(V.shape[1])])
    s[s == 0] = 1.0
    return V * s[None, :]


def match_order(Vn: np.ndarray, Vp: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Reorder the columns of Vn (full 46-space) to the previous refit's by absolute cosine (Hungarian); returns (perm, |cos|)."""
    k = Vn.shape[1]
    if Vp is None:
        return np.arange(k), np.full(k, np.nan)
    from scipy.optimize import linear_sum_assignment

    Cc = np.abs(Vp.T @ Vn)
    r, c = linear_sum_assignment(-Cc)
    perm = c[np.argsort(r)]
    return perm, Cc[np.arange(k), perm]


def pc_schedule(Z: np.ndarray, dates: pd.DatetimeIndex, k: int = K) -> list[dict]:
    """Per refit: week w, holding weeks [w, next), live columns, eigenvalues, loadings V (N, k) in the full market space (order
    matched to the previous refit, signs by the largest loading), the full eigen-decomposition (for the variance-weighted family)."""
    N = Z.shape[1]
    W = Z.shape[0]
    rw = refit_weeks(dates)
    out, Vp = [], None
    for m, w in enumerate(rw):
        live = live_at(Z, w)
        if len(live) < 2 * k:
            continue
        lam, Vl = eig_desc(corr_window(Z, w, live))
        Vk = np.zeros((N, k))
        Vk[live] = largest_sign(Vl[:, :k])
        perm, cos = match_order(Vk, Vp)
        Vk = Vk[:, perm]
        lamk = lam[:k][perm]
        nxt = rw[m + 1] if m + 1 < len(rw) else W
        out.append({"w": int(w), "hold": np.arange(w, nxt), "live": live, "lam": lam, "lamk": lamk, "V": Vk, "Vl_all": Vl,
                    "cos_prev": cos})
        Vp = Vk
    return out


# ============================================================================ factor regressors / targets
def zero(Z: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(Z), Z, 0.0)


def factor_xy(Z: np.ndarray, T: np.ndarray, sched: list[dict], frames: list[np.ndarray] | None = None, lag: int = LAG):
    """Current-loadings regressors X (B, W, k) and targets Y (B, W, k).
    frames: per refit an array (N, k) or (B, N, k); default the schedule's PC loadings. T is the target panel aligned with the
    regressor rows (row w = the outcome of week w+1; futhz.target(Z) for the real data)."""
    W, N = Z.shape
    z0 = zero(Z)
    t0 = zero(T)
    CZ = np.vstack([np.zeros((1, N)), np.cumsum(z0, axis=0)])
    first = frames[0] if frames is not None else sched[0]["V"]
    B = first.shape[0] if first.ndim == 3 else 1
    k = first.shape[-1]
    X = np.full((B, W, k), np.nan)
    scales = []
    for m, r in enumerate(sched):
        U = frames[m] if frames is not None else r["V"]
        if U.ndim == 2:
            U = U[None]
        w, h = r["w"], r["hold"]
        h = h[h >= lag - 1]
        win = z0[w - WIN + 1:w + 1]
        s = np.einsum("tn,bnk->btk", win, U).std(axis=1, ddof=1)            # (B, k)
        scales.append(s)
        if not len(h):
            continue
        S = CZ[h + 1] - CZ[h + 1 - lag]                                      # (H, N)
        X[:, h] = np.sign(np.einsum("hn,bnk->bhk", S, U))
    Y = factor_y(T, sched, frames, scales, lag)
    return X, Y, scales


def factor_y(T: np.ndarray, sched: list[dict], frames, scales: list[np.ndarray], lag: int = LAG) -> np.ndarray:
    """Targets v' T[w'] / s for the holding rows of every refit (T aligned with the regressor rows)."""
    W, N = T.shape
    t0 = zero(T)
    first = frames[0] if frames is not None else sched[0]["V"]
    B = first.shape[0] if first.ndim == 3 else 1
    k = first.shape[-1]
    Y = np.full((B, W, k), np.nan)
    tf = np.isfinite(T).any(axis=1)
    for m, r in enumerate(sched):
        U = frames[m] if frames is not None else r["V"]
        if U.ndim == 2:
            U = U[None]
        h = r["hold"]
        h = h[(h >= lag - 1) & tf[h]]
        if not len(h):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            Y[:, h] = np.einsum("hn,bnk->bhk", t0[h], U) / scales[m][:, None, :]
    return Y


def market_xy(Z: np.ndarray, T: np.ndarray | None = None):
    X = FH.regressor(Z, LAG, "sign")
    return X, (FH.target(Z) if T is None else T)


# ============================================================================ per-series slopes
def _sums(X: np.ndarray, Y: np.ndarray, rows: np.ndarray):
    """X, Y (..., W, S); rows (W,) -> n, sx, sy, sxx, sxy (..., S)."""
    m = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
    Xm = np.where(m, X, 0.0)
    Ym = np.where(m, Y, 0.0)
    return m.sum(-2), Xm.sum(-2), Ym.sum(-2), (Xm * Xm).sum(-2), (Xm * Ym).sum(-2)


def slopes(n, sx, sy, sxx, sxy):
    with np.errstate(invalid="ignore", divide="ignore"):
        den = sxx - sx * sx / np.maximum(n, 1)
        num = sxy - sx * sy / np.maximum(n, 1)
        return np.where((n > 2) & (den > 1e-12), num / den, np.nan)


def series_b(X: np.ndarray, Y: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, sx, sy, sxx, sxy = _sums(X, Y, rows)
    return slopes(n, sx, sy, sxx, sxy), n


def min_n(cell: str) -> int:
    return MIN_N_HO if cell == "HO" else MIN_N


def mkt_avg(Xm: np.ndarray, Ym: np.ndarray, rows: np.ndarray, cell: str, incl: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    b, n = series_b(Xm, Ym, rows)
    if incl is None:
        incl = (n >= min_n(cell)) & np.isfinite(b)
    return float(np.nanmean(np.where(incl, b, np.nan), axis=-1)), incl


def pc_avg(Xp: np.ndarray, Yp: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(B,) mean of the k slot slopes."""
    b, _ = series_b(Xp, Yp, rows)
    return np.nanmean(b, axis=-1)


def d_stat(Xp, Yp, Xm, Ym, rows, cell) -> dict:
    pa = float(pc_avg(Xp, Yp, rows)[0])
    ma, incl = mkt_avg(Xm, Ym, rows, cell)
    bpc, _ = series_b(Xp[0], Yp[0], rows)
    return {"D": pa - ma, "pc_avg": pa, "mkt_avg": ma, "n_mkt": int(incl.sum()), "b_pc": bpc, "incl": incl}


# ============================================================================ null families of D
def haar_frames(sched: list[dict], N: int, B: int, rng, k: int = K) -> list[np.ndarray]:
    """Random orthonormal k-frames in each refit's live market space (Haar: QR of a Gaussian with the R-diagonal sign fix)."""
    out = []
    for r in sched:
        L = len(r["live"])
        G = rng.standard_normal((B, L, k))
        Q, R = np.linalg.qr(G)
        Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
        U = np.zeros((B, N, k))
        U[:, r["live"]] = Q
        out.append(U)
    return out


def spec_frames(sched: list[dict], N: int, B: int, rng, k: int = K) -> list[np.ndarray]:
    """Variance-weighted random frames: k random directions drawn from N(0, C_t) (V diag(lam)^1/2 G, the market space's own
    eigenvalue spectrum), orthonormalised. High-variance directions are drawn more often, as the PCs are, but at random."""
    out = []
    for r in sched:
        L = len(r["live"])
        G = rng.standard_normal((B, L, k))
        A = np.einsum("lm,m,bmk->blk", r["Vl_all"], np.sqrt(np.maximum(r["lam"], 0)), G)
        Q, R = np.linalg.qr(A)
        U = np.zeros((B, N, k))
        U[:, r["live"]] = Q
        out.append(U)
    return out


def family_frames(Z, T, sched, frames_fn, B, rng, cellrows: dict, chunk: int = 100) -> dict:
    """PCavg of random frames per cell: {cell: (B,)} (the run subtracts the real MKTavg: raw family of D)."""
    N = Z.shape[1]
    out = {c: [] for c in cellrows}
    done = 0
    while done < B:
        b = min(chunk, B - done)
        fr = frames_fn(sched, N, b, rng)
        Xr, Yr, _ = factor_xy(Z, T, sched, fr)
        for c, rows in cellrows.items():
            out[c].append(pc_avg(Xr, Yr, rows))
        done += b
    return {c: np.concatenate(v) for c, v in out.items()}


def shift_family(Xp, Yp, Xm, Ym, cellrows: dict, shifts: np.ndarray, incl: dict) -> dict:
    """Regressors of every series (PC slots and markets) circularly shifted by a common s >= 52 weeks against the real targets."""
    out = {c: np.empty(len(shifts)) for c in cellrows}
    for j, s in enumerate(shifts):
        xp = np.roll(Xp, int(s), axis=1)
        xm = np.roll(Xm, int(s), axis=0)
        for c, rows in cellrows.items():
            out[c][j] = float(pc_avg(xp, Yp, rows)[0]) - mkt_avg(xm, Ym, rows, c, incl[c])[0]
    return out


def flip_family(Xp, Yp, Xm, Ym, cellrows: dict, S: np.ndarray, incl: dict) -> dict:
    """Regressors multiplied by random signs per 13-week block, common across all series."""
    out = {c: np.empty(S.shape[0]) for c in cellrows}
    for j in range(S.shape[0]):
        g = S[j][:, None]
        for c, rows in cellrows.items():
            out[c][j] = float(pc_avg(Xp * g[None], Yp, rows)[0]) - mkt_avg(Xm * g, Ym, rows, c, incl[c])[0]
    return out


def week_boot(Xp, Yp, Xm, Ym, rows: np.ndarray, incl: np.ndarray, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    """Stationary bootstrap of the cell's weeks (mean block 13), all series together; D* - D (centred)."""
    ix = np.flatnonzero(rows)
    if len(ix) < 10:
        return np.full(B, np.nan)
    G = np.zeros((B, len(rows)))
    G[:, ix] = counts_from_index(sb_index(len(ix), B, block, rng), len(ix))

    def wsum(X, Y):
        m = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
        Xm_ = np.where(m, X, 0.0)
        Ym_ = np.where(m, Y, 0.0)
        return G @ m, G @ Xm_, G @ Ym_, G @ (Xm_ * Xm_), G @ (Xm_ * Ym_)

    bp = slopes(*wsum(Xp[0], Yp[0])).mean(axis=1)
    bm = slopes(*wsum(Xm, Ym))
    bm = np.nanmean(np.where(incl[None, :], bm, np.nan), axis=1)
    d0 = float(pc_avg(Xp, Yp, rows)[0]) - mkt_avg(Xm, Ym, rows, "IS", incl)[0]
    return bp - bm - d0


def lines_from(fams: dict, centred: set[str]) -> tuple[float, float, dict]:
    return FH.lines_from(fams, centred)


def tail_p(x: float, fams: dict, centred: set[str], side: str) -> float:
    return FH.tail_p(x, fams, centred, side)


def pctsm_verdict(D: dict, lines: dict) -> dict:
    """supports iff D_IS > hi_IS and D_P > hi_P in at least two of P1, P2, P3; contradicts iff D_IS < lo_IS."""
    up = {c: bool(D[c] > lines[c][1]) for c in PER}
    n_up = sum(up.values())
    sup = bool(D["IS"] > lines["IS"][1]) and n_up >= 2
    con = bool(D["IS"] < lines["IS"][0])
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "is_above": bool(D["IS"] > lines["IS"][1]),
            "periods_above": up, "n_periods_above": n_up, "is_below": con}


# ============================================================================ daily arrays and the factor-trend book
def daily_arrays(pre, names: list[str] | None = None) -> dict:
    names = names or VC.official_names(pre.names)
    ks = np.array([pre.names.index(n) for n in names])
    ret = pre.ret[:, ks]
    hb = pre.has_bar[:, ks]
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = pd.DataFrame(pre.raw[:, ks]).ffill().to_numpy()
        sig = pd.DataFrame(pre.sigma[:, ks]).ffill().to_numpy()
        fx = pd.DataFrame(pre.fx[:, ks]).ffill().to_numpy()
        sd = sig / (pre.mult[ks][None, :] * math.sqrt(pre.cfg.ppy) * fx * np.abs(raw))
        cf = pre.cost_side[:, ks] / (np.abs(raw) * pre.mult[ks][None, :] * fx)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
    r = np.where(hb & np.isfinite(ret), ret, 0.0)
    prev = np.vstack([np.full((1, len(ks)), np.nan), sd[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        zd = np.where(np.isfinite(prev), r / prev, 0.0)
    zd = np.clip(zd, -10.0, 10.0)
    roll = pre.rolled[:, ks] & hb
    return {"dates": pre.dates, "names": names, "r": r, "sd": sd, "zd": zd, "cf": np.where(np.isfinite(cf), cf, 0.0), "roll": roll}


def ewmac_markets(zd: np.ndarray) -> np.ndarray:
    """Per market: mean over V11's three speeds of EWM_fast - EWM_slow (trendsr.engine.ewm_mean_noadjust) of the cumulative
    vol-normalised return. Linear in the series, so a portfolio's EWMAC = its loadings x these (the current-loadings backcast)."""
    from ai_trader.research.trendsr import engine as E

    Pz = np.cumsum(zd, axis=0)
    out = np.zeros_like(Pz)
    for a, b in SPEEDS:
        for i in range(Pz.shape[1]):
            out[:, i] += E.ewm_mean_noadjust(Pz[:, i], 2.0 / (a + 1)) - E.ewm_mean_noadjust(Pz[:, i], 2.0 / (b + 1))
    return out / len(SPEEDS)


def _roll_meanabs(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean of |x| over w rows along axis 1 (NaN until w rows), x (B, L, k)."""
    c = np.cumsum(np.abs(x), axis=1)
    c = np.concatenate([np.zeros_like(c[:, :1]), c], axis=1)
    out = np.full(x.shape, np.nan)
    out[:, w - 1:] = (c[:, w:] - c[:, :-w]) / w
    return out


def forecast_window(Dw: np.ndarray, U: np.ndarray) -> np.ndarray:
    """V11's TS forecast path on a backcast window: raw = U' EWMAC; tsn = raw x 10 / trailing mean|raw| (256); trend = clip 20;
    master = trend x 10 / trailing mean|trend| (256), clip 20; EWM alpha 0.5 (noadjust), clip 20 (fastv11.signals with the XS half
    removed). Dw (L, N), U (B, N, k) -> (B, L, k) (NaN while warming up)."""
    from scipy.signal import lfilter

    raw = np.einsum("ln,bnk->blk", Dw, U)
    with np.errstate(invalid="ignore", divide="ignore"):
        tsn = raw * (10.0 / _roll_meanabs(raw, NORM_W))
        trend = np.clip(tsn, -20.0, 20.0)
        t0 = np.where(np.isfinite(trend), trend, 0.0)
        ma = _roll_meanabs(t0, NORM_W)
        master = np.clip(np.where(np.isfinite(trend), trend * (10.0 / ma), np.nan), -20.0, 20.0)
    m0 = np.where(np.isfinite(master), master, 0.0)
    sm = lfilter([0.5], [1.0, -0.5], m0, axis=1)
    return np.where(np.isfinite(master), np.clip(sm, -20.0, 20.0), np.nan)


def book_positions(A: dict, Dm: np.ndarray, sched: list[dict], ends: np.ndarray, frames: list[np.ndarray] | None = None):
    """Unscaled market notionals n (B, T, N): for every session t from a refit's week-end session up to the next refit's, the
    forecast F_j,t on the current loadings, exposure e_j = F/10 x (TAU / sqrt k) / (PC daily vol x 16) with the PC daily vol = sd of
    v_j' zd over the 252 sessions to the refit, market z-exposure x = sum_j e_j v_j, notional = x / the market's daily vol at t."""
    T, N = A["zd"].shape
    first = frames[0] if frames is not None else sched[0]["V"]
    B = first.shape[0] if first.ndim == 3 else 1
    k = first.shape[-1]
    n = np.zeros((B, T, N))
    sd = np.where(np.isfinite(A["sd"]), A["sd"], np.inf)
    for m, r in enumerate(sched):
        U = frames[m] if frames is not None else r["V"]
        if U.ndim == 2:
            U = U[None]
        e0 = int(ends[r["w"]])
        e1 = int(ends[r["hold"][-1] + 1]) if r["hold"][-1] + 1 < len(ends) else T
        a0 = e0 - BACK
        if a0 < 0:
            continue
        Fw = forecast_window(Dm[a0:e1], U)[:, e0 - a0:]                       # sessions e0 .. e1-1
        zv = np.einsum("ln,bnk->blk", A["zd"][e0 - VOL_LOOK_D + 1:e0 + 1], U).std(axis=1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            e = np.nan_to_num(Fw) / 10.0 * (TAU / math.sqrt(k)) / (zv[:, None, :] * 16.0)
        x = np.einsum("blk,bnk->bln", e, U)
        n[:, e0:e1] = x / sd[e0:e1][None]
    return n


def book_returns(A: dict, n: np.ndarray, cost_mult: float = 1.0, start: int = 0) -> dict:
    """Net daily returns (B, T): a trailing vol scalar k_t = min(4, TAU / realised vol of the unscaled gross over the past 252
    sessions (>= 126; 1 before)), positions k_t n_t, gross_{t+1} = pos_t . r_{t+1}, cost_{t+1} = |pos_t - pos_{t-1}| . cf_t +
    2 |pos_t| . cf_{t+1} on roll days."""
    B, T, N = n.shape
    r = A["r"]
    gu = np.zeros((B, T))
    gu[:, 1:] = np.einsum("btn,tn->bt", n[:, :-1], r[1:])
    live = np.abs(n).sum(-1) > 0
    kk = np.ones((B, T))
    gs = pd.DataFrame(gu.T)
    sdv = gs.where(pd.DataFrame(np.vstack([np.zeros((1, B), bool), live[:, :-1].T]))).rolling(VOL_LOOK_D, min_periods=VOL_MIN_D).std()
    sdv = sdv.shift(1).to_numpy().T * math.sqrt(252.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        kk = np.where(np.isfinite(sdv) & (sdv > 0), np.minimum(LEV_CAP, TAU / sdv), 1.0)
    pos = n * kk[:, :, None]
    gross = np.zeros((B, T))
    gross[:, 1:] = np.einsum("btn,tn->bt", pos[:, :-1], r[1:])
    dpos = np.abs(np.diff(pos, axis=1, prepend=0.0))
    cdec = np.einsum("btn,tn->bt", dpos, A["cf"]) * cost_mult
    croll = np.zeros((B, T))
    croll[:, 1:] = 2.0 * np.einsum("btn,tn->bt", np.abs(pos[:, :-1]), A["cf"][1:] * A["roll"][1:]) * cost_mult
    cost = np.zeros((B, T))
    cost[:, 1:] = cdec[:, :-1] + croll[:, 1:]
    net = gross - cost
    f = int(np.argmax(live.any(0))) + 1
    f = max(f, start)
    net[:, :f] = np.nan
    gross[:, :f] = np.nan
    turn = dpos.sum(-1)
    return {"net": net, "gross": gross, "cost": cost, "k": kk, "turn": turn}


def cell_sharpe(x: np.ndarray, dates: pd.DatetimeIndex, cells=("IS", "P1", "P2", "P3", "HO")) -> dict:
    return {c: sharpe_d(x[in_cell(dates, c)]) for c in cells}


def boot_sharpe_centred(x: np.ndarray, B: int, rng, block: float = BLOCK_D) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s0 = sharpe_d(x)
    out = np.empty(B)
    for i0 in range(0, B, 250):
        idx = sb_index(len(x), min(250, B - i0), block, rng)
        X = x[idx]
        out[i0:i0 + len(X)] = X.mean(axis=1) / X.std(axis=1, ddof=1) * math.sqrt(252.0) - s0
    return out


def pctrend_verdict(S: dict, lines: dict) -> dict:
    """supports iff S_IS > 0 and S_IS > hi_IS and S_P >= lo_P for P1, P2, P3; contradicts iff S_IS < lo_IS."""
    ok_p = {c: bool(S[c] >= lines[c][0]) for c in PER}
    sup = bool(S["IS"] > 0 and S["IS"] > lines["IS"][1] and all(ok_p.values()))
    con = bool(S["IS"] < lines["IS"][0])
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "periods_ok": ok_p}


# ============================================================================ Ward-cluster arm
def ward_frames(Z: np.ndarray, sched: list[dict], k: int = K) -> list[np.ndarray]:
    """Per refit: k Ward clusters of the live markets on sqrt(2 (1 - corr)); each cluster portfolio = equal weights over its
    members, unit Euclidean norm (columns orthogonal by construction)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    N = Z.shape[1]
    out = []
    for r in sched:
        Cm = corr_window(Z, r["w"], r["live"])
        Dd = np.sqrt(np.maximum(2.0 * (1.0 - Cm), 0.0))
        np.fill_diagonal(Dd, 0.0)
        lab = fcluster(linkage(squareform(Dd, checks=False), "ward"), k, "maxclust")
        U = np.zeros((N, k))
        for j in range(1, k + 1):
            mem = r["live"][lab == j]
            if len(mem):
                U[mem, j - 1] = 1.0 / math.sqrt(len(mem))
        out.append(U)
    return out


# ============================================================================ bookkeeping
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
