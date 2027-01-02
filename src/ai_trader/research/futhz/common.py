"""FUTHZ common layer (IDEATION-25 2027-01-02d, programme 3; spec research/ideation/2027-01-02d_candidates.md section 6 items 3,
10 and 12, section 7 rows 4-5, section 1 PS-1(d) / RB-1 rows).

Questions (V11's panel: the official 46 markets of the frozen TRENDSR futures panel, v11hrp.common.setup / fastv11.precompute):
  * MEC-FUT-TSMTERM: the pooled time-series-momentum lag structure. Weekly vol-standardised log returns z[i, w]; separate pooled
    regressions (market fixed effects, no time effects) of z[i, w+1] on sign(sum of z[i, w-L+1 .. w]) for L = 1, 4, 13, 26, 52
    weeks. H1: b26 > 0 and b52 > 0 above their upper lines and b1 <= 0, b4 <= 0 below their lower lines, in each of P1, P2, P3.
  * OVL-V11-SPEEDTILT: V11 with its three EWMAC speed weights re-chosen each January from the expanding-window lag coefficients.
  * DIR-FUT-WKREV: -sign(4-week vol-standardised return) per market at equal risk, weekly, at the engine's costs, vol-targeted.

Constructions (fixed in the premise, before any outcome):
  * weeks: W-FRI periods of the engine's union grid; a market's weekly log return = sum of its daily log returns log(1 + ret) on
    its own bars in the week (ret = the engine's roll-gap-cleaned daily return; a day with 1 + ret <= 0 is dropped); NaN if fewer
    than MIN_BARS_W bars;
  * vol: the engine's blended daily vol in return units, sigma_d = pre.sigma / (mult x sqrt(ppy) x FX x |close|) (vol_abs / close),
    taken at the last session of week w-1 (forward filled; known at the week's start); z[i, w] = r[i, w] / (sigma_d x sqrt(5)),
    clipped to +-ZCAP (count disclosed);
  * regressors: S_L[i, w] = sum of z[i, w-L+1 .. w] over finite weeks, valid if at least ceil(COVER x L) of the L weeks are finite;
    sign regressor sign(S_L) (the verdict); level S_L / sqrt(count) an arm; target z[i, w+1]; a row belongs to a cell by the target
    week's last session;
  * market fixed effects: b = sum_i sum_w (x - xbar_i)(y - ybar_i) / sum_i sum_w (x - xbar_i)^2 within the cell.

Segments: IS 2010-01-01 .. 2026-06-30 (P1 2010-18, P2 2019-22, P3 2023-26H1); HO 2026-07-01 .. 2026-12-22; 2005-09 an arm.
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
OUT = ROOT / "data" / "research" / "futhz"
CAP = OUT / "append"
SCR = Path(os.environ.get("FUTHZ_SCRATCH") or (Path(tempfile.gettempdir()) / "futhz_scratch"))
VERSION = "futhz.v1"
PROGRAMME = "FUTHZ"
SEED = 20270103
SQ = math.sqrt(252.0)
IS0 = pd.Timestamp("2010-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PRE0, PRE1 = pd.Timestamp("2005-01-01"), pd.Timestamp("2009-12-31")
PERIODS = {"P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
PER = ("P1", "P2", "P3")
LAGS = (1, 4, 13, 26, 52)
SLOW = (26, 52)
FAST = (1, 4)
TEST_LAGS = FAST + SLOW
MIN_BARS_W = 3
ZCAP = 10.0
COVER = 0.8
BLOCK_W = 13                                   # week blocks (bootstrap mean block; sign-flip block)
MIN_SHIFT_W = 52                               # >= 1 year
N_BOOT = 2000
HAIRCUT = 0.5                                  # DCHK22
PLANT_B52 = 0.025                              # the ideation's stated slow scale (0.02-0.03 sd per week); not estimated
SPEEDS = ((16, 64), (32, 128), (64, 256))
SPEED_CENTROID = tuple((a + b) / 2.0 - 1.0 for a, b in SPEEDS)   # sessions: 39, 79, 159 (kernel centroid of EWMAC on price)
TAU = 0.20
LEV_CAP = 4.0
RB1_IS_SHARPE = 0.566
RB1_V11_2010 = 0.379
RB1_V11_VOL = 0.126
RB1_SHA16 = "1392e4c88ee00ff1"
RB1_DYNT = 0.4723                              # H-COMPA-22 stored (DYNT dynamic stream, 1988-05-31 .. 2026-06-30)
RB1_STATIC = 0.3961                            # H-COMPA-22 stored 'static' (the static 12-month stream)
FAM = "V11U"                                   # registry label (ledger: TREND)
FAM_D = "DESKAUD"                              # descriptive ids (no trial count)
IDS = ("D-FUTHZ-P", "D-V11-SPEEDS", "MEC-FUT-TSMTERM", "OVL-V11-SPEEDTILT", "DIR-FUT-WKREV",
       "MEC-FUT-TSMTERM-L", "OVL-V11-SPEEDTILT-L", "DIR-FUT-WKREV-L")
PRIOR = {"MEC-FUT-TSMTERM": 0.233, "OVL-V11-SPEEDTILT": 0.03, "DIR-FUT-WKREV": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/futhz" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/futhz/ or the scratch dir)")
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


def sharpe_d(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * SQ) if s > 0 else float("nan")


def sharpe_w(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * math.sqrt(52.0)) if s > 0 else float("nan")


def in_cell(dates: pd.DatetimeIndex, cell: str, end: pd.Timestamp | None = None) -> np.ndarray:
    if cell == "IS":
        a, b = IS0, IS1
    elif cell == "HO":
        a, b = CUT, (end or pd.Timestamp("2100-01-01"))
    elif cell == "PRE":
        a, b = PRE0, PRE1
    elif cell == "LONG":
        a, b = pd.Timestamp("1988-01-01"), pd.Timestamp("2009-12-31")
    elif cell == "ALL":
        a, b = pd.Timestamp("1900-01-01"), pd.Timestamp("2100-01-01")
    else:
        a, b = PERIODS[cell]
    d = pd.DatetimeIndex(dates)
    return np.asarray((d >= a) & (d <= b))


def sb_index(n: int, B: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap index (B, n), mean block `block`, circular (v11vt.common.sb_index)."""
    p = 1.0 / block
    idx = np.empty((B, n), np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    fresh = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def counts_from_index(idx: np.ndarray, n: int) -> np.ndarray:
    B = idx.shape[0]
    flat = (idx + (np.arange(B) * n)[:, None]).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n).astype(np.float64)


def nw_t(x: np.ndarray, lag: int = 13) -> float:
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


# ============================================================================ engine
def base():
    """(pre, M, SIG): V11HRP's setup (V11U's OFFICIAL engine inputs: U47, the official 46 in every year) and V11's signals."""
    from ai_trader.research.v11hrp import common as H

    pre, M = H.setup()
    return pre, M, F.signals(pre, M)


# ============================================================================ weekly panel
def weekly_panel(pre: F.Pre, names: list[str] | None = None) -> dict:
    """Weekly vol-standardised panel of the given markets (default: the official 46) from the engine's arrays."""
    names = names or VC.official_names(pre.names)
    ks = np.array([pre.names.index(n) for n in names])
    dates = pre.dates
    ret = pre.ret[:, ks]
    hb = pre.has_bar[:, ks]
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.where(hb & np.isfinite(ret) & (1.0 + ret > 0), np.log1p(np.where(np.isfinite(ret), ret, 0.0)), np.nan)
        raw = pd.DataFrame(pre.raw[:, ks]).ffill().to_numpy()
        sig = pd.DataFrame(pre.sigma[:, ks]).ffill().to_numpy()
        fx = pd.DataFrame(pre.fx[:, ks]).ffill().to_numpy()
        sd = sig / (pre.mult[ks][None, :] * math.sqrt(pre.cfg.ppy) * fx * np.abs(raw))
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, np.nan)
    wk = dates.to_period("W-FRI").asi8
    starts = np.r_[0, np.flatnonzero(np.diff(wk) != 0) + 1]
    ends = np.r_[starts[1:] - 1, len(dates) - 1]
    fin = np.isfinite(lr)
    R = np.add.reduceat(np.where(fin, lr, 0.0), starts, axis=0)
    NB = np.add.reduceat(fin.astype(np.int64), starts, axis=0)
    R = np.where(NB >= MIN_BARS_W, R, np.nan)
    SDw = sd[ends]                                    # vol known at the week's last session
    prev = np.vstack([np.full((1, len(ks)), np.nan), SDw[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        Z = R / (prev * math.sqrt(5.0))
    nclip = int((np.abs(Z) > ZCAP).sum())
    Z = np.clip(Z, -ZCAP, ZCAP)
    # engine cost fraction per side of notional at the week's last session, and roll flags per week
    cs = pre.cost_side[:, ks]
    with np.errstate(invalid="ignore", divide="ignore"):
        cfrac = cs / (np.abs(raw) * pre.mult[ks][None, :] * fx)
    cfrac = np.where(np.isfinite(cfrac), cfrac, np.nan)[ends]
    roll = np.add.reduceat((pre.rolled[:, ks] & hb).astype(np.int64), starts, axis=0) > 0
    return {"dates": dates[ends], "names": list(names), "cls": pre.cls[ks], "Z": Z, "R": R, "SD": SDw, "prev_sd": prev,
            "nbars": NB, "n_clip": nclip, "cfrac": cfrac, "roll": roll, "starts": starts, "ends": ends}


def regressor(Z: np.ndarray, L: int, kind: str = "sign") -> np.ndarray:
    """S_L[w] = sum z[w-L+1 .. w] over finite weeks; valid with >= ceil(COVER L) finite weeks."""
    fin = np.isfinite(Z)
    cz = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(np.where(fin, Z, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(fin, axis=0)])
    W = Z.shape[0]
    S = np.full(Z.shape, np.nan)
    N = np.zeros(Z.shape)
    if L <= W:
        S[L - 1:] = cz[L:] - cz[:-L]
        N[L - 1:] = cn[L:] - cn[:-L]
    need = max(1, math.ceil(COVER * L))
    S = np.where(N >= need, S, np.nan)
    if kind == "sign":
        return np.sign(S)
    if kind == "level":
        with np.errstate(invalid="ignore", divide="ignore"):
            return S / np.sqrt(N)
    raise ValueError(kind)


def skip_regressor(Z: np.ndarray, L: int, skip: int, kind: str = "sign") -> np.ndarray:
    """S over weeks w-L+1 .. w-skip (12-1 style)."""
    a = regressor(Z, L, "level")
    b = regressor(Z, skip, "level") if skip > 0 else np.zeros_like(a)
    fin = np.isfinite(Z)
    cn = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(fin, axis=0)])
    nL = np.zeros(Z.shape)
    nS = np.zeros(Z.shape)
    nL[L - 1:] = cn[L:] - cn[:-L]
    if skip > 0:
        nS[skip - 1:] = cn[skip:] - cn[:-skip]
    S = a * np.sqrt(np.maximum(nL, 1)) - np.nan_to_num(b) * np.sqrt(np.maximum(nS, 1))
    return np.sign(S) if kind == "sign" else S / np.sqrt(np.maximum(nL - nS, 1))


def target(Z: np.ndarray) -> np.ndarray:
    Y = np.full(Z.shape, np.nan)
    Y[:-1] = Z[1:]
    return Y


def target_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The date of row w's target (the next week's last session); the last row has none."""
    d = list(dates[1:]) + [pd.Timestamp("2200-01-01")]
    return pd.DatetimeIndex(d)


# ============================================================================ fixed-effects regression
def suff(X: np.ndarray, Y: np.ndarray, rows: np.ndarray) -> dict:
    """Per-market sufficient statistics on the rows (bool (W,)) where both are finite: arrays (W, K) masked."""
    m = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
    Xm = np.where(m, X, 0.0)
    Ym = np.where(m, Y, 0.0)
    return {"M": m.astype(np.float64), "X": Xm, "Y": Ym, "XX": Xm * Xm, "XY": Xm * Ym}


def b_from_sums(n, sx, sy, sxx, sxy) -> np.ndarray:
    """b per leading row from per-market sums (..., K)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = n > 1
        num = np.where(ok, sxy - sx * sy / np.where(ok, n, 1.0), 0.0).sum(axis=-1)
        den = np.where(ok, sxx - sx * sx / np.where(ok, n, 1.0), 0.0).sum(axis=-1)
        return np.where(den > 0, num / den, np.nan)


def fe_b(X: np.ndarray, Y: np.ndarray, rows: np.ndarray) -> float:
    s = suff(X, Y, rows)
    return float(b_from_sums(s["M"].sum(0), s["X"].sum(0), s["Y"].sum(0), s["XX"].sum(0), s["XY"].sum(0)))


def fe_parts(X: np.ndarray, Y: np.ndarray, rows: np.ndarray):
    """Per-market numerator / denominator contributions (K,) (market-block bootstrap)."""
    s = suff(X, Y, rows)
    n, sx, sy, sxx, sxy = (s[k].sum(0) for k in ("M", "X", "Y", "XX", "XY"))
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = n > 1
        num = np.where(ok, sxy - sx * sy / np.where(ok, n, 1.0), 0.0)
        den = np.where(ok, sxx - sx * sx / np.where(ok, n, 1.0), 0.0)
    return num, den


def fe_weighted(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, G: np.ndarray) -> np.ndarray:
    """b under week weights G (B, W) (week-block bootstrap counts)."""
    s = suff(X, Y, rows)
    return b_from_sums(G @ s["M"], G @ s["X"], G @ s["Y"], G @ s["XX"], G @ s["XY"])


def fe_signflip(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, S: np.ndarray) -> np.ndarray:
    """b with the regressor multiplied by week signs S (B, W) common across markets."""
    s = suff(X, Y, rows)
    n = s["M"].sum(0)[None, :]
    sy = s["Y"].sum(0)[None, :]
    sxx = s["XX"].sum(0)[None, :]
    return b_from_sums(n, S @ s["X"], sy, sxx, S @ s["XY"])


def fe_diag(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, lag: int = 13) -> dict:
    """Diagnostics only (never a rule): iid OLS t, market-clustered t and Driscoll-Kraay (week sums, Newey-West) t of the FE b."""
    m = np.isfinite(X) & np.isfinite(Y) & rows[:, None]
    n = m.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xb = np.where(n > 0, np.where(m, X, 0).sum(0) / np.maximum(n, 1), 0)
        yb = np.where(n > 0, np.where(m, Y, 0).sum(0) / np.maximum(n, 1), 0)
    xt = np.where(m, X - xb, 0.0)
    yt = np.where(m, Y - yb, 0.0)
    sxx = (xt * xt).sum()
    if sxx <= 0:
        return {"b": float("nan"), "t_ols": float("nan"), "t_mkt": float("nan"), "t_dk": float("nan")}
    b = (xt * yt).sum() / sxx
    e = np.where(m, yt - b * xt, 0.0)
    N = m.sum()
    dof = max(N - m.shape[1] - 1, 1)
    s2 = (e * e).sum() / dof
    t_ols = b / math.sqrt(s2 / sxx)
    h_i = (xt * e).sum(0)
    t_mkt = b / math.sqrt((h_i @ h_i) / sxx ** 2)
    h_w = (xt * e).sum(1)
    h_w = h_w[rows]
    hw = h_w - 0.0
    nn = len(hw)
    s = hw @ hw
    for j in range(1, min(lag, nn - 1) + 1):
        s += 2 * (1 - j / (lag + 1)) * (hw[j:] @ hw[:-j])
    t_dk = b / math.sqrt(max(s, 1e-300) / sxx ** 2)
    return {"b": float(b), "t_ols": float(t_ols), "t_mkt": float(t_mkt), "t_dk": float(t_dk), "n_obs": int(N)}


# ============================================================================ null families (per lag, per cell)
def shift_family(Xs: dict, Y: np.ndarray, cellrows: dict, shifts: np.ndarray) -> dict:
    """(i) the regressor panel circularly shifted by a common s >= 52 weeks against the real target (own autocorrelation
    destroyed; the cross-section of both panels and the vol path kept). {L: {cell: array}}."""
    out = {L: {c: np.empty(len(shifts)) for c in cellrows} for L in Xs}
    for j, s in enumerate(shifts):
        for L, X in Xs.items():
            Xr = np.roll(X, int(s), axis=0)
            for c, rows in cellrows.items():
                out[L][c][j] = fe_b(Xr, Y, rows)
    return out


def sign_signs(W: int, B: int, rng, block: int = BLOCK_W) -> np.ndarray:
    nb = W // block + 1
    g = rng.choice([-1.0, 1.0], size=(B, nb))
    return np.repeat(g, block, axis=1)[:, :W]


def signflip_family(Xs: dict, Y: np.ndarray, cellrows: dict, S: np.ndarray) -> dict:
    """(iv) the regressor multiplied by random signs per 13-week block, common across markets."""
    return {L: {c: fe_signflip(X, Y, rows, S) for c, rows in cellrows.items()} for L, X in Xs.items()}


def planted_Y(Xs: dict, Y: np.ndarray, s: int, plant: dict) -> np.ndarray:
    """Planted world: y* = sum_L plant[L] x_L + the real target panel circularly shifted by a common s (noise with the real
    cross-section and vol path, no own lag structure)."""
    Yn = np.roll(Y, int(s), axis=0)
    out = Yn.copy()
    for L, beta in plant.items():
        out = out + beta * np.nan_to_num(Xs[L])
        out = np.where(np.isfinite(Xs[L]), out, np.nan)
    return out


def planted_family(Xs: dict, Y: np.ndarray, cellrows: dict, shifts: np.ndarray, plant: dict) -> dict:
    out = {L: {c: np.empty(len(shifts)) for c in cellrows} for L in Xs}
    for j, s in enumerate(shifts):
        Yp = planted_Y(Xs, Y, s, plant)
        for L, X in Xs.items():
            for c, rows in cellrows.items():
                out[L][c][j] = fe_b(X, Yp, rows)
    return out


def week_boot(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    """(ii) stationary bootstrap of the cell's weeks (mean block 13 weeks), the whole cross-section of (target, regressor) pairs
    moving together; returns b* - b (centred on a planted zero coefficient)."""
    ix = np.flatnonzero(rows)
    if len(ix) < 10:
        return np.full(B, np.nan)
    b0 = fe_b(X, Y, rows)
    idx = sb_index(len(ix), B, block, rng)
    G = np.zeros((B, len(rows)))
    G[:, ix] = counts_from_index(idx, len(ix))
    return fe_weighted(X, Y, rows, G) - b0


def market_boot(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, B: int, rng) -> np.ndarray:
    """(v) market-block bootstrap (markets resampled with replacement, each with all its weeks); b* - b."""
    num, den = fe_parts(X, Y, rows)
    live = np.flatnonzero(den > 0)
    if len(live) < 3:
        return np.full(B, np.nan)
    b0 = num[live].sum() / den[live].sum()
    d = rng.multinomial(len(live), np.full(len(live), 1.0 / len(live)), size=B).astype(float)
    return (d @ num[live]) / (d @ den[live]) - b0


def lines_from(fams: dict, centred: set[str]) -> tuple[float, float, dict]:
    """Widest q05 / q95 over families; families named in `centred` are centred on their own median."""
    per = {}
    for k, v in fams.items():
        v = np.asarray(v, float)
        if k in centred:
            v = v - np.nanmedian(v)
        per[k] = (q(v, 0.05), q(v, 0.95))
    lo = min(a for a, _ in per.values())
    hi = max(b for _, b in per.values())
    return lo, hi, per


def tail_p(b: float, fams: dict, centred: set[str], side: str) -> float:
    """Largest one-sided tail fraction over families (the calibrated p; centred families on their own median)."""
    ps = []
    for k, v in fams.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        if k in centred:
            v = v - np.median(v)
        ps.append(float((v >= b).mean()) if side == "pos" else float((v <= b).mean()))
    return max(ps) if ps else float("nan")


def holm(ps: dict) -> dict:
    k = sorted(ps, key=lambda x: ps[x])
    m = len(k)
    out, run = {}, 0.0
    for i, key in enumerate(k):
        run = max(run, min(1.0, (m - i) * ps[key]))
        out[key] = run
    return out


def tsm_verdict(b: dict, lines: dict, pvals: dict) -> dict:
    """The registered rule. b[L][cell], lines[L][cell] = (lo, hi), pvals[L][cell] = {'pos': p, 'neg': p}.
    supports: in each of P1, P2, P3: b26 > hi, b52 > hi, b1 < lo, b4 < lo; and the Holm-adjusted per-lag p (max over periods of
    the one-sided calibrated p, in the claimed direction) <= 0.05 for all four lags.
    contradicts: b1 > hi and b4 > hi in at least two of the three periods."""
    cond = {}
    for c in PER:
        cond[c] = {L: (b[L][c] > lines[L][c][1]) if L in SLOW else (b[L][c] < lines[L][c][0]) for L in TEST_LAGS}
    per_lag_p = {L: max(pvals[L][c]["pos" if L in SLOW else "neg"] for c in PER) for L in TEST_LAGS}
    hp = holm(per_lag_p)
    all_lines = all(all(v.values()) for v in cond.values())
    holm_ok = all(v <= 0.05 for v in hp.values())
    fast_up = sum(1 for c in PER if b[1][c] > lines[1][c][1] and b[4][c] > lines[4][c][1])
    v = "supports" if (all_lines and holm_ok) else ("contradicts" if fast_up >= 2 else "inconclusive")
    return {"verdict": v, "conditions": cond, "per_lag_p": per_lag_p, "holm": hp, "all_line_conditions": all_lines,
            "holm_ok": holm_ok, "fast_up_periods": fast_up}


# ============================================================================ DIR-FUT-WKREV weekly book
def wkrev_book(P: dict, sig: np.ndarray, cost_mult: float = 1.0, warm: int = 26, look: int = 52) -> dict:
    """Weekly book: position for week w+1 = sig[w] (in {-1, 0, +1}) x (TAU / sqrt(n_w)) / annual vol, scaled by a trailing
    realised-vol scalar (past `look` weeks of the unscaled book, min `warm`, cap LEV_CAP; 1 before); gross = sum notional x
    simple weekly return; cost = |change in notional| x the engine's cost fraction per side (+ both legs in a roll week)."""
    Z, R, SD = P["Z"], P["R"], P["SD"]
    W, K = Z.shape
    ann = SD * 16.0                                   # ppy 256
    okk = np.isfinite(sig) & (sig != 0) & np.isfinite(ann) & (ann > 0)
    n = okk.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(okk, sig * (TAU / np.sqrt(np.maximum(n, 1)))[:, None] / ann, 0.0)
    Rs = np.where(np.isfinite(R), np.expm1(R), 0.0)
    gross_u = np.zeros(W)
    gross_u[1:] = (v[:-1] * Rs[1:]).sum(1)
    k = np.ones(W)
    for w in range(1, W):
        past = gross_u[max(1, w - look):w]
        past = past[past != 0]
        if len(past) >= warm:
            sd = past.std(ddof=1) * math.sqrt(52.0)
            k[w] = min(LEV_CAP, TAU / sd) if sd > 0 else 1.0
    pos = v * k[:, None]                              # notional held over week w+1, decided at w
    gross = np.zeros(W)
    gross[1:] = (pos[:-1] * Rs[1:]).sum(1)
    cf = np.where(np.isfinite(P["cfrac"]), P["cfrac"], 0.0) * cost_mult
    prevpos = np.vstack([np.zeros((1, K)), pos[:-1]])
    traded = np.abs(pos - prevpos)
    cost_dec = (traded * cf).sum(1)                   # paid at the decision week-end, charged to week w+1
    rollc = np.zeros(W)
    rollc[1:] = (2.0 * np.abs(pos[:-1]) * cf[1:] * P["roll"][1:]).sum(1)
    cost = np.zeros(W)
    cost[1:] = cost_dec[:-1] + rollc[1:]
    net = gross - cost
    first = int(np.argmax(n > 0)) + 1 if (n > 0).any() else W
    net[:first] = np.nan
    gross[:first] = np.nan
    return {"net": pd.Series(net, index=P["dates"]), "gross": pd.Series(gross, index=P["dates"]),
            "cost": pd.Series(np.where(np.isnan(net), np.nan, cost), index=P["dates"]), "k": k, "n": n}


def cell_sharpes(x: pd.Series, cells=CELLS, end=None) -> dict:
    x = x.dropna()
    return {c: sharpe_w(x[in_cell(x.index, c, end)].to_numpy()) for c in cells}


def boot_sharpe_centred(x: np.ndarray, B: int, rng, block: float = BLOCK_W) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s0 = sharpe_w(x)
    idx = sb_index(len(x), B, block, rng)
    X = x[idx]
    sd = X.std(axis=1, ddof=1)
    return X.mean(axis=1) / sd * math.sqrt(52.0) - s0


# ============================================================================ speed tilt
def speed_raw(frames: dict, names: list[str]) -> dict:
    """Per market: (3, n_own) raw EWMAC price differences d_p on the market's own rows (engine.instrument_signals' pairs)."""
    from ai_trader.research.trendsr import engine as E

    out = {}
    for nm in names:
        P = frames[nm]["adj"].astype(float).to_numpy()
        ds = []
        for a, b in SPEEDS:
            ds.append(E.ewm_mean_noadjust(P, 2.0 / (a + 1)) - E.ewm_mean_noadjust(P, 2.0 / (b + 1)))
        out[nm] = np.vstack(ds)
    return out


def tsn_for(raw: np.ndarray, w: np.ndarray) -> np.ndarray:
    from ai_trader.research.trendsr import engine as E

    return E.normalise_signal((w[:, None] * raw).sum(0), cap=None)


def lag_to_speed(L: int) -> int:
    """Nearest EWMAC speed (log distance of kernel centroids): a cumulative L-week window's centroid is 2.5 L sessions."""
    c = 2.5 * L
    return int(np.argmin([abs(math.log(c / s)) for s in SPEED_CENTROID]))


def tilt_weights(coefs: dict) -> np.ndarray:
    """Speed weights from lag coefficients: each speed gets the sum of the positive coefficients of the lags mapped to it,
    normalised to 1; all zero -> V11's equal blend."""
    w = np.zeros(3)
    for L, b in coefs.items():
        if np.isfinite(b) and b > 0:
            w[lag_to_speed(L)] += b
    return w / w.sum() if w.sum() > 0 else np.full(3, 1.0 / 3.0)


def tilted_pre(pre: F.Pre, raws: dict, year_w: dict, first_year: int = 2010) -> F.Pre:
    """pre with tsn replaced: for sessions in year y >= first_year the TS forecast is normalise(sum_p w_y,p d_p) (the normaliser
    runs on the full history under w_y, so it only uses values known at t); earlier sessions keep V11's equal blend."""
    import dataclasses

    new = []
    yrs_all = pre.dates.year.to_numpy()
    for k, nm in enumerate(pre.names):
        if nm not in raws:
            new.append(pre.tsn[k])
            continue
        r = raws[nm]
        rows = pre.rows[k]
        yrs = yrs_all[rows]
        base_ = tsn_for(r, np.full(3, 1.0 / 3.0))
        out = base_.copy()
        cache = {}
        for y, w in year_w.items():
            if y < first_year:
                continue
            key = tuple(np.round(w, 12))
            if key not in cache:
                cache[key] = tsn_for(r, np.asarray(w, float))
            sel = yrs == y
            out[sel] = cache[key][sel]
        new.append(out)
    return dataclasses.replace(pre, tsn=new)


def expanding_coefs(P: dict, year: int, kind: str = "sign") -> dict:
    """Pooled FE lag coefficients on every target week ending before January 1 of `year` (the panel's full history)."""
    Y = target(P["Z"])
    td = target_dates(P["dates"])
    rows = np.asarray(td < pd.Timestamp(f"{year}-01-01"))
    return {L: fe_b(regressor(P["Z"], L, kind), Y, rows) for L in LAGS}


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
