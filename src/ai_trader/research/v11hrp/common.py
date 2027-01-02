"""V11HRP common layer (IDEATION-24 2027-01-02c, programme 7; spec research/ideation/2027-01-02c_candidates.md section 6 item 14).

The claim: inside V11's frozen engine (v11u.fastv11, the TRENDSR V11 rule on the official 46 markets; same signals, same vol
targeting, same IDM formula, same buffer, same costs), replace V11's equal risk budget per market (1/n) by hierarchical risk
parity (HRP) budgets fitted point in time, and compare net Sharpe.

Constructions (fixed in the premise, before any HRP outcome):
  * universe and engine: fastv11.precompute on v11u.common.panel_frames() (U47 = the 46 V11 markets + YM), mask = the official 46
    in every year (v11u.universes.fixed), exactly as V11U's OFFICIAL run (RB-1: IS Sharpe 0.566, 2005-01-04 .. 2026-06-30);
  * risk budget: fastv11.simulate's per-market weight `wcopy` (1/n over the in-universe, tradable, live markets; total 1). In V11
    the position is SIGNAL / 10 x tau x wcopy x IDM / sigma, so wcopy is a risk budget on vol-normalised positions. HRP replaces
    wcopy only; the IDM is recomputed from the new weights by the engine's own formula (W' rho W with the engine's EWM correlations,
    cap 4), so the sleeve keeps its vol target;
  * HRP fit: at each month's first session t (origin), on the markets in the engine's universe at t, the Pearson correlation of the
    engine's daily returns (roll-gap-cleaned adjusted-price returns, trendsr.data.roll_frame 'cal') over the 252 sessions of the
    union grid ending at t (pairwise complete; a pair with fewer than MIN_PAIR common returns takes the engine's EWM correlation at
    t), clipped to PSD (trb_core.shrink_psd, delta 0), then trb_core.w_hrp (H-TRB-3's HRP: single linkage on sqrt((1 - rho) / 2),
    quasi-diagonal order, recursive bisection with inverse-variance cluster weights; on a correlation matrix every market has unit
    variance, so the budgets differ from 1/n only through the clustering). Information: returns through the close of t; positions
    set at t earn from t + 1 (the engine's timing), so the fit is point in time;
  * daily weights: from origin t until the next origin, each market in the universe on that day takes its origin weight; a market
    that enters between origins takes 1/n of that day; weights are renormalised to sum 1 over the day's universe;
  * costs: the engine's base cost model (tick x multiplier + commission per side; both legs on roll-cost days); an arm doubles them.

Segments: IS 2010-01-01 .. 2026-06-30 (the ideation's 2010-26H1; periods P1 2010-18, P2 2019-22, P3 2023-26H1); HO 2026-07-01 ..
the panel end (2026-12-22). The engine starts 2005-01; weights are fitted from the first origin with a universe (2005) so both
streams share the engine's warm-up, and only days in the segments are scored.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import trb_core as TB
from ai_trader.research.v11u import common as VC
from ai_trader.research.v11u import fastv11 as F

ROOT = VC.ROOT
OUT = ROOT / "data" / "research" / "v11hrp"
CAP = OUT / "append"
SCR = Path(os.environ.get("V11HRP_SCRATCH") or (Path(tempfile.gettempdir()) / "v11hrp_scratch"))
VERSION = "v11hrp.v1"
PROGRAMME = "V11HRP"
SEED = 20270227
WIN = 252
MIN_PAIR = 150
MIN_PAIR_W = 40
CORR_KIND = "weekly"                           # fixed by the premise's asynchronous-close rule (premise.build)
SQ = math.sqrt(252.0)
IS0 = pd.Timestamp("2010-01-01")
IS1 = pd.Timestamp("2026-06-30")
CUT = pd.Timestamp("2026-07-01")
PERIODS = {"P1": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30"))}
CELLS = ("IS", "P1", "P2", "P3", "HO")
RB1_IS_SHARPE = 0.566                          # V11U report, OFFICIAL 2005-01-04 .. 2026-06-30
BOOT_BLOCK_W = 13.0                            # stationary bootstrap mean block (weeks)
N_BOOT = 2000
HAIRCUT = 0.5                                  # DCHK22
FAMILY = "V11U"                                # the registry label V11U's ids used (ledger: TREND)
IDS = ("D-V11HRP-P", "OVL-V11-HRP", "OVL-V11-HRP-L")
PRIOR = {"OVL-V11-HRP": 0.03, "OVL-V11-HRP-L": 0.03}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def log(*a) -> None:
    from datetime import UTC, datetime

    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/v11hrp" not in s and not s.startswith(str(SCR.resolve()).replace("\\", "/")):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/v11hrp/ or the scratch dir)")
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


# ============================================================================ engine
def setup():
    """(pre, C_official): fastv11.precompute on U47 exactly as v11u.sleeve.setup, mask = the official 46 in every year."""
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as R
    from ai_trader.research.v11u import universes as U

    fr, meta, _cls = VC.panel_frames()
    fx, rf = R.fx_dict(), D.irx()
    pre = F.precompute(fr, meta, fx, rf)
    C = F.year_mask(pre, U.fixed(VC.official_names(pre.names)))
    return pre, C


def universe(pre: F.Pre, C: np.ndarray, SIGNAL: np.ndarray) -> np.ndarray:
    """fastv11.simulate's `uni` mask (in-universe, tradable, begun, alive, finite EWM sd)."""
    sizeable = np.isfinite(SIGNAL) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    return pre.tradable & began & pre.alive & (C > 0) & pre.ok


def simulate_w(pre: F.Pre, C: np.ndarray, SIGNAL: np.ndarray, W: np.ndarray | None = None, cost_mult: float = 1.0) -> pd.Series:
    """fastv11.simulate (class_eq False, keep_inst False) line for line, with the per-market risk budget `wcopy` replaced by W
    (T, K; used where the engine's universe holds, 0 elsewhere) when W is given, and costs scaled by cost_mult. With W None and
    cost_mult 1 it equals fastv11.simulate exactly (premise check rb1_equal)."""
    E = F.E
    cfg = pre.cfg
    T, K = SIGNAL.shape
    U = C > 0
    sizeable = np.isfinite(SIGNAL) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    uni = pre.tradable & began & pre.alive & U & pre.ok
    act = uni & sizeable
    cf = np.where(uni, C, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    if W is None:
        wcopy = np.where(uni, (1.0 / np.maximum(n_act, 1))[:, None], 0.0)
    else:
        wcopy = np.where(uni, W, 0.0)
    Wt = wcopy * cf
    wcw = (Wt * Wt).sum(axis=1) + 2.0 * (Wt[:, pre.iu] * Wt[:, pre.ju] * pre.corr).sum(axis=1)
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
    cost_side = pre.cost_side * cost_mult
    nav = np.full(T, np.nan)
    pnl = np.zeros(T)
    cost = np.zeros(T)
    Npos = np.zeros((T, K))
    cumc = np.zeros((T + 1, K))
    gapN = np.zeros((T, K))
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
            c_t = traded * cost_side[t]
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
            pnl[t + 1] = float(gi.sum())
            E_ = E_ + pnl[t + 1] - cost[t + 1] + E_ * rf[t]
    base = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] - cost[1:]) / base
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    s = pd.Series(net, index=pre.dates).iloc[t0:]
    s.attrs["cost_frac"] = float(np.nansum(cost[t0:] / np.where(np.isfinite(nav) & (nav > 0), nav, np.nan)[t0:]))
    return s


# ============================================================================ HRP weights
def origins(pre: F.Pre, uni: np.ndarray) -> np.ndarray:
    """Row index of each month's first session on which the universe holds at least 2 markets."""
    d = pre.dates
    first = np.r_[True, d.month[1:] != d.month[:-1]]
    ok = uni.sum(axis=1) >= 2
    return np.flatnonzero(first & ok)


def weekly_sums(pre: F.Pre, t: int, cols: np.ndarray) -> np.ndarray:
    """Week (W-FRI) sums of the engine's daily returns over rows t - WIN + 1 .. t; NaN where a market has no return that week."""
    lo = max(0, t - WIN + 1)
    X = pre.ret[lo: t + 1][:, cols]
    wk = pre.dates[lo: t + 1].to_period("W-FRI").asi8
    starts = np.r_[0, np.flatnonzero(np.diff(wk) != 0) + 1]
    fin = np.isfinite(X)
    S = np.add.reduceat(np.where(fin, X, 0.0), starts, axis=0)
    N = np.add.reduceat(fin.astype(int), starts, axis=0)
    return np.where(N > 0, S, np.nan)


def trailing_corr(pre: F.Pre, t: int, cols: np.ndarray, kind: str = "daily") -> np.ndarray:
    """Pairwise-complete Pearson correlation of the engine's returns over rows t - WIN + 1 .. t (union grid): daily returns
    (kind 'daily') or their W-FRI week sums (kind 'weekly', for asynchronous closes); pairs with fewer than MIN_PAIR common daily
    returns (MIN_PAIR_W common weeks) take the engine's EWM correlation at t. PSD-clipped (shrink_psd delta 0)."""
    X = pre.ret[max(0, t - WIN + 1): t + 1][:, cols] if kind == "daily" else weekly_sums(pre, t, cols)
    need = MIN_PAIR if kind == "daily" else MIN_PAIR_W
    m = np.isfinite(X).astype(float)
    Z = np.where(np.isfinite(X), X, 0.0)
    n = m.T @ m
    sx = Z.T @ m
    sxx = (Z * Z).T @ m
    sxy = Z.T @ Z
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = sx / n
        my = sx.T / n
        cov = sxy / n - mx * my
        vx = sxx / n - mx * mx
        vy = sxx.T / n - my * my
        R = cov / np.sqrt(vx * vy)
    k = len(cols)
    pos = {(int(a), int(b)): p for p, (a, b) in enumerate(zip(pre.iu, pre.ju))}
    for i in range(k):
        for j in range(i + 1, k):
            if not (n[i, j] >= need and np.isfinite(R[i, j])):
                a, b = int(cols[i]), int(cols[j])
                R[i, j] = R[j, i] = pre.corr[t, pos[(min(a, b), max(a, b))]]
    np.fill_diagonal(R, 1.0)
    R = np.clip(R, -1.0, 1.0)
    return TB.shrink_psd(R, delta=0.0, floor=1e-6)


def bisect(S: np.ndarray, order) -> np.ndarray:
    """Recursive bisection with inverse-variance cluster weights on a given leaf order (trb_core.w_hrp's loop)."""
    n = len(S)
    w = np.ones(n)
    clusters = [list(order)]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) <= 1:
                continue
            h = len(c) // 2
            c1, c2 = c[:h], c[h:]

            def cvar(ix):
                sub = S[np.ix_(ix, ix)]
                iv = 1.0 / np.diag(sub)
                iv = iv / iv.sum()
                return float(iv @ sub @ iv)
            v1, v2 = cvar(c1), cvar(c2)
            a = 1 - v1 / (v1 + v2)
            w[c1] *= a
            w[c2] *= 1 - a
            nxt += [c1, c2]
        clusters = nxt
    return w / w.sum()


def tree_order(S: np.ndarray, method: str = "single") -> np.ndarray:
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    sd = np.sqrt(np.diag(S))
    R = S / np.outer(sd, sd)
    D = np.sqrt(np.clip((1 - R) / 2, 0.0, None))
    np.fill_diagonal(D, 0.0)
    return leaves_list(linkage(squareform(D, checks=False), method=method))


def w_hrp(S: np.ndarray, method: str = "single") -> np.ndarray:
    """HRP with a linkage choice; method 'single' is trb_core.w_hrp (premise check hrp_equals_trb)."""
    if len(S) == 1:
        return np.ones(1)
    return TB.w_hrp(S) if method == "single" else bisect(S, tree_order(S, method))


def origin_mats(pre: F.Pre, uni: np.ndarray, kind: str = "daily") -> list[tuple[int, np.ndarray, np.ndarray]]:
    """[(t, cols, R)] at every origin."""
    out = []
    for t in origins(pre, uni):
        cols = np.flatnonzero(uni[t])
        out.append((int(t), cols, trailing_corr(pre, int(t), cols, kind)))
    return out


def daily_weights(pre: F.Pre, uni: np.ndarray, vecs: list[tuple[int, np.ndarray, np.ndarray]]) -> np.ndarray:
    """(T, K) risk budgets from origin vectors [(t, cols, w)]: held until the next origin; entrants between origins take 1/n of
    the day; renormalised over the day's universe. Before the first origin: 1/n."""
    T, K = uni.shape
    n = uni.sum(axis=1)
    W = np.where(uni, 1.0 / np.maximum(n, 1)[:, None], 0.0)
    ts = [v[0] for v in vecs] + [T]
    for i, (t, cols, w) in enumerate(vecs):
        base = np.zeros(K)
        base[cols] = w
        has = np.zeros(K, bool)
        has[cols] = True
        rows = slice(t, ts[i + 1])
        u = uni[rows]
        blk = np.where(u & has[None, :], base[None, :], np.where(u, 1.0 / np.maximum(n[rows], 1)[:, None], 0.0))
        s = blk.sum(axis=1, keepdims=True)
        W[rows] = np.where(s > 0, blk / np.where(s > 0, s, 1.0), 0.0)
    return W


# ============================================================================ statistics
def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * SQ) if s > 0 else float("nan")


def cell_rows(idx: pd.DatetimeIndex, cell: str, end: pd.Timestamp | None = None) -> np.ndarray:
    if cell == "IS":
        a, b = IS0, IS1
    elif cell == "HO":
        a, b = CUT, (end or pd.Timestamp("2100-01-01"))
    else:
        a, b = PERIODS[cell]
    return np.asarray((idx >= a) & (idx <= b))


def pair_frame(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    return pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()


def d_cells(a: pd.Series, b: pd.Series) -> dict:
    """D = Sharpe(a) - Sharpe(b) per cell (daily net returns, sqrt 252)."""
    j = pair_frame(a, b)
    out = {}
    for c in CELLS:
        m = cell_rows(j.index, c)
        x = j[m]
        out[c] = {"D": sharpe(x.a) - sharpe(x.b), "sa": sharpe(x.a), "sb": sharpe(x.b), "n": int(m.sum())}
    return out


def week_moments(j: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """Per ISO week: count, sum a, sum a^2, sum b, sum b^2 of the daily pair."""
    wk = j.index.to_period("W-SUN")
    g = pd.DataFrame({"n": 1.0, "a": j.a, "a2": j.a ** 2, "b": j.b, "b2": j.b ** 2}, index=j.index).groupby(wk).sum()
    return g[["n", "a", "a2", "b", "b2"]].to_numpy(), g.index


def sb_weeks(nw: int, B: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap index (B, nw) over weeks, mean block `block` (circular)."""
    p = 1.0 / block
    idx = np.empty((B, nw), np.int64)
    idx[:, 0] = rng.integers(0, nw, B)
    new = rng.random((B, nw)) < p
    fresh = rng.integers(0, nw, (B, nw))
    for t in range(1, nw):
        idx[:, t] = np.where(new[:, t], fresh[:, t], (idx[:, t - 1] + 1) % nw)
    return idx


def boot_d(Mw: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sharpe difference from resampled week moments (daily Sharpe, sqrt 252)."""
    s = Mw[idx].sum(axis=1)
    n = s[:, 0]
    ma, mb = s[:, 1] / n, s[:, 3] / n
    va = (s[:, 2] - n * ma * ma) / (n - 1)
    vb = (s[:, 4] - n * mb * mb) / (n - 1)
    return (ma / np.sqrt(va) - mb / np.sqrt(vb)) * SQ


def boot_family(a: pd.Series, b: pd.Series, B: int = N_BOOT, seed: int = SEED) -> dict:
    """Centred stationary bootstrap of paired weeks per cell: quantiles of (D_b - D) ('+') and its mirror ('-')."""
    j = pair_frame(a, b)
    rng = np.random.default_rng(seed)
    out = {}
    for c in CELLS:
        x = j[cell_rows(j.index, c)]
        if len(x) < 40:
            out[c] = None
            continue
        Mw, _ = week_moments(x)
        d0 = sharpe(x.a) - sharpe(x.b)
        db = boot_d(Mw, sb_weeks(len(Mw), B, BOOT_BLOCK_W, rng)) - d0
        out[c] = {"plus": db, "minus": -db}
    return out


def q(a, p) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


def lines_of(fams: dict[str, np.ndarray]) -> dict:
    """Widest q05 / q95 over the families (each already centred or raw as registered)."""
    lo = min(q(v, 0.05) for v in fams.values())
    hi = max(q(v, 0.95) for v in fams.values())
    return {"lo": lo, "hi": hi, "per_family": {k: {"q05": q(v, 0.05), "q50": q(v, 0.50), "q95": q(v, 0.95), "n": int(np.isfinite(v).sum())}
                                                for k, v in fams.items()}}


def verdict_is(cells: dict, lines: dict) -> str:
    """IS supports iff D_IS > 0 and D_IS > hi_IS and every period's D >= its lo; contradicts iff D_IS < lo_IS."""
    d = cells["IS"]["D"]
    if d > 0 and d > lines["IS"]["hi"] and all(cells[p]["D"] >= lines[p]["lo"] for p in PERIODS):
        return "supports"
    if d < lines["IS"]["lo"]:
        return "contradicts"
    return "inconclusive"


def verdict_ho(v_is: str, cells: dict, lines: dict) -> str:
    d = cells["HO"]["D"]
    if v_is == "supports" and d > 0 and d > lines["HO"]["hi"]:
        return "supports"
    if d < lines["HO"]["lo"]:
        return "contradicts"
    return "inconclusive"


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
