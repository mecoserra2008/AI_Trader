"""ECMDTW core: log-space legs, a point-in-time VECM with a companion-form h-step forecast converted to price space with
exp(), and a strictly causal band-limited DTW lead-lag. Registered in research/hypotheses_pending/ECMDTW.yaml.

Legs u (log space): log P (beta-1 pairs, NAV, controls); calendar u_A = log F - c tau, u_B = log P; LETF u = log implied
index. z = u_A - beta u_B - mu, beta = 1 from replication theory (controls: Johansen on the training window).
VECM: du_X,t = c_X + alpha_X z_{t-1} + sum_i gamma_Xi du_A,t-i + delta_Xi du_B,t-i + e.
DTW: z-normalised du of both legs in consecutive WIN-bar windows, Sakoe-Chiba band BAND; a window's lag / distance are
only applied to the bars of the NEXT window (never to its own bars), so no bar sees data at or after itself.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.research.pairs.spread import gearing, implied_log_index, session_flags
from ai_trader.research.spreads2 import core as C

PAIRS = ("PAXG_USDC", "BTC_CAL", "NVDL_NVDA", "CONL_COIN", "XAUT_PAXG", "XAUT_XAU", "PAXG_XAU", "BTC_USDC", "ETH_USDC",
         "SOXL_SOXX", "IBIT_BTC", "BZ_CL", "SPCX_TSLA")
PMAX = 6
WIN = 72  # 6 h windows
BAND = 30  # Sakoe-Chiba half-width in bars
STAB_N, STAB_RANGE = 3, 2  # stable = last 3 closed windows valid, lag range <= 2 bars
MIN_LIVE = 0.8
MARGINS = (1.0, 1.5, 2.0)
OUT = C.ROOT / "data" / "research" / "ecmdtw"


# ------------------------------------------------------------------------------------------------------------ legs
@dataclass
class Legs:
    uA: np.ndarray
    uB: np.ndarray
    duA: np.ndarray
    duB: np.ndarray
    gA: np.ndarray  # dollar elasticity of leg A to its u (LETF gearing, else 1)
    gB: np.ndarray
    pA: np.ndarray  # last price (for price-space targets)
    pB: np.ndarray


def legs(p: C.Panel) -> Legs:
    ps, idx = p.ps, p.idx
    ac = C.klines(ps.a).close.reindex(idx).ffill().to_numpy(float)
    bc = C.klines(ps.b).close.reindex(idx).ffill().to_numpy(float)
    one = np.ones(len(idx))
    gA, gB = one, one.copy()
    if ps.kind == "letf":
        ic = session_flags(idx, 5).is_close.to_numpy()
        uA, uB = implied_log_index(ac, ic, ps.k_a), implied_log_index(bc, ic, ps.k_b)
        gA, gB = gearing(ac, ic, ps.k_a), gearing(bc, ic, ps.k_b)
    elif ps.kind == "cal":
        tau = ((pd.Timestamp(ps.expiry, tz="UTC") - idx) / pd.Timedelta(days=365.25)).to_numpy(float)
        carry = pd.Series(p.fb).rolling(7 * C.DAY, min_periods=C.DAY).sum().to_numpy() * 365.0 / 7.0
        uA, uB = np.log(ac) - carry * tau, np.log(bc)
    else:
        uA, uB = np.log(ac), np.log(bc)
    return Legs(uA, uB, np.r_[np.nan, np.diff(uA)], np.r_[np.nan, np.diff(uB)], gA, gB, ac, bc)


def johansen_beta(uA: np.ndarray, uB: np.ndarray, mask: np.ndarray) -> float:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    ok = mask & np.isfinite(uA) & np.isfinite(uB)
    Y = np.column_stack([uA[ok], uB[ok]])[:: 3]  # 15 m thinning keeps it light; beta is a levels relation
    v = coint_johansen(Y, det_order=0, k_ar_diff=1).evec[:, 0]
    return float(-v[1] / v[0])


# ------------------------------------------------------------------------------------------------------------ VECM
@dataclass
class VECM:
    beta: float
    mu: float
    p: int
    lags: dict  # (eq, var) -> tuple of lags, eq / var in {"A", "B"}
    coef: dict  # eq -> {"c", "alpha", ("A", i), ("B", i)}
    n: int
    bic: float

    @property
    def kappa(self) -> float:
        return self.coef["A"]["alpha"] - self.beta * self.coef["B"]["alpha"]

    @property
    def maxlag(self) -> int:
        return max([1] + [max(v) for v in self.lags.values() if v])


def zseries(L: Legs, beta: float, mu: float, d: np.ndarray | None = None) -> np.ndarray:
    """z = u_A - beta u_B - mu, or d - mu when the replication deviation d is supplied (LETF re-anchoring, beta 1)."""
    return (d - mu) if d is not None else (L.uA - beta * L.uB - mu)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    return np.r_[np.full(k, np.nan), x[:-k]] if k else x


def _design(L: Legs, z: np.ndarray, lagsets: tuple, rows: np.ndarray) -> np.ndarray:
    la, lb = lagsets
    cols = [np.ones(len(rows)), _shift(z, 1)[rows]] + [_shift(L.duA, i)[rows] for i in la] + [_shift(L.duB, i)[rows] for i in lb]
    return np.column_stack(cols)


def fit_rows(L: Legs, z: np.ndarray, live: np.ndarray, train: np.ndarray, P: int) -> np.ndarray:
    """Training rows usable with up to P lags: both legs printed in t and t-1, all inputs finite."""
    live_prev = np.r_[False, live[:-1]]
    ok = train & live & live_prev & np.isfinite(L.duA) & np.isfinite(L.duB) & np.isfinite(_shift(z, 1))
    for i in range(1, P + 1):
        ok &= np.isfinite(_shift(L.duA, i)) & np.isfinite(_shift(L.duB, i))
    return np.flatnonzero(ok)


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def fit_vecm(L: Legs, live: np.ndarray, train: np.ndarray, beta: float, d: np.ndarray | None = None,
             p: int | None = None, extra: dict | None = None) -> VECM:
    """OLS VECM on the training mask. p by system BIC over 0..PMAX unless given; extra = {(eq, var): lag} adds one
    cross-leg lag (the DTW lag) to one equation."""
    z0 = zseries(L, beta, 0.0, d)
    okz = train & np.isfinite(z0)
    mu = float(np.mean(z0[okz]))
    z = z0 - mu
    xlag = max([0] + list((extra or {}).values()))
    rows = fit_rows(L, z, live, train, max(PMAX, xlag))
    yA, yB = L.duA[rows], L.duB[rows]
    n = len(rows)
    best = None
    for q in ([p] if p is not None else range(PMAX + 1)):
        ls = tuple(range(1, q + 1))
        X = _design(L, z, (ls, ls), rows)
        _, eA = _ols(yA, X)
        _, eB = _ols(yB, X)
        S = np.cov(np.vstack([eA, eB]), bias=True)
        bic = n * math.log(max(np.linalg.det(S), 1e-300)) + 2 * X.shape[1] * math.log(n)
        if best is None or bic < best[1]:
            best = (q, bic)
    q, bic = best
    ls = tuple(range(1, q + 1))
    lags = {("A", "A"): ls, ("A", "B"): ls, ("B", "A"): ls, ("B", "B"): ls}
    for (eq, var), k in (extra or {}).items():
        if k > q:
            lags[(eq, var)] = ls + (k,)
    coef = {}
    for eq, y in (("A", yA), ("B", yB)):
        la, lb = lags[(eq, "A")], lags[(eq, "B")]
        b, _ = _ols(y, _design(L, z, (la, lb), rows))
        c = {"c": b[0], "alpha": b[1]}
        c.update({("A", i): v for i, v in zip(la, b[2:2 + len(la)])})
        c.update({("B", i): v for i, v in zip(lb, b[2 + len(la):])})
        coef[eq] = c
    return VECM(beta, mu, q, lags, coef, n, float(bic))


def companion(m: VECM) -> np.ndarray:
    """State s_t = [1, z_t, du_A,t .. du_A,t-P+1, du_B,t .. du_B,t-P+1]; s_{t+1} = M s_t."""
    P = m.maxlag
    D = 2 + 2 * P
    iA, iB = 2, 2 + P
    M = np.zeros((D, D))
    M[0, 0] = 1.0
    rows = {}
    for eq in ("A", "B"):
        r = np.zeros(D)
        c = m.coef[eq]
        r[0], r[1] = c["c"], c["alpha"]
        for (var, i), v in ((k, v) for k, v in c.items() if isinstance(k, tuple)):
            r[(iA if var == "A" else iB) + i - 1] += v
        rows[eq] = r
    M[iA], M[iB] = rows["A"], rows["B"]
    M[1] = rows["A"] - m.beta * rows["B"]
    M[1, 1] += 1.0
    for blk in (iA, iB):
        for k in range(1, P):
            M[blk + k, blk + k - 1] = 1.0
    return M


def states(L: Legs, z: np.ndarray, P: int) -> np.ndarray:
    cols = [np.ones(len(z)), z] + [_shift(L.duA, k) for k in range(P)] + [_shift(L.duB, k) for k in range(P)]
    return np.column_stack(cols)


def forecast(m: VECM, L: Legs, z: np.ndarray, horizons) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """E[sum_{k=1..h} du_A,t+k], E[sum du_B] for every bar t (using data up to t only) and each h."""
    M = companion(m)
    P = m.maxlag
    S = np.nan_to_num(states(L, z, P))
    bad = ~np.isfinite(z)
    eA, eB = np.zeros(M.shape[0]), np.zeros(M.shape[0])
    eA[2], eB[2 + P] = 1.0, 1.0
    rA, rB = eA @ M, eB @ M
    wA, wB = np.zeros_like(rA), np.zeros_like(rB)
    out = {}
    hs = sorted(set(horizons))
    for k in range(1, hs[-1] + 1):
        wA, wB = wA + rA, wB + rB
        if k in hs:
            fa, fb = S @ wA, S @ wB
            fa[bad], fb[bad] = np.nan, np.nan
            out[k] = (fa, fb)
        rA, rB = rA @ M, rB @ M
    return out


def edge_bp(fa: np.ndarray, fb: np.ndarray, L: Legs, hedge: np.ndarray) -> np.ndarray:
    """Expected $ P&L of a long spread ($1 of A, hedge $ of B) over the horizon, bp of A notional: exp() back to price space."""
    gA = np.where(np.isfinite(L.gA), L.gA, 1.0)
    gB = np.where(np.isfinite(L.gB), L.gB, 1.0)
    return 1e4 * (gA * np.expm1(fa) + hedge * gB * np.expm1(fb))


def price_targets(fa: np.ndarray, fb: np.ndarray, L: Legs) -> tuple[np.ndarray, np.ndarray]:
    """Expected leg prices at the horizon (limit-price anchors): P exp(E sum du) (LETF: through the fund's gearing)."""
    gA = np.where(np.isfinite(L.gA), L.gA, 1.0)
    gB = np.where(np.isfinite(L.gB), L.gB, 1.0)
    return L.pA * (1 + gA * np.expm1(fa)), L.pB * (1 + gB * np.expm1(fb))


def hac_alpha(L: Legs, live: np.ndarray, mask: np.ndarray, m: VECM, d: np.ndarray | None = None) -> dict:
    """alpha_A, alpha_B with Newey-West SEs (auto lag) on the given rows, VECM spec m (refit on these rows)."""
    import statsmodels.api as sm
    z = zseries(L, m.beta, m.mu, d)
    rows = fit_rows(L, z, live, mask, m.maxlag)
    n = len(rows)
    lag = int(math.floor(4 * (n / 100) ** (2 / 9)))
    out = {"n": n, "nw_lag": lag}
    for eq, y in (("A", L.duA[rows]), ("B", L.duB[rows])):
        X = _design(L, z, (m.lags[(eq, "A")], m.lags[(eq, "B")]), rows)
        r = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
        out[f"alpha_{eq}"], out[f"se_{eq}"], out[f"t_{eq}"] = float(r.params[1]), float(r.bse[1]), float(r.tvalues[1])
    aA, aB = out["alpha_A"], out["alpha_B"]
    out["kappa"] = aA - m.beta * aB
    out["half_life_h"] = math.log(2) / abs(out["kappa"]) * 5 / 60 if out["kappa"] else float("inf")
    den = aB - aA
    out["gg_share_A"] = float(aB / den) if den else float("nan")  # Gonzalo-Granger weight of leg A in the common factor
    return out


# ------------------------------------------------------------------------------------------------------------ DTW
def dtw_band(x: np.ndarray, y: np.ndarray, band: int = BAND) -> tuple[float, list[tuple[int, int]]]:
    """Sakoe-Chiba constrained DTW on squared differences: (sqrt of the cumulative cost / path length, warping path)."""
    n, m = len(x), len(y)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    xs, ys = x.tolist(), y.tolist()
    for i in range(1, n + 1):
        xi, Di, Dp = xs[i - 1], D[i], D[i - 1]
        for j in range(max(1, i - band), min(m, i + band) + 1):
            c = xi - ys[j - 1]
            a, b, e = Dp[j], Di[j - 1], Dp[j - 1]
            Di[j] = c * c + (a if a < b and a < e else (b if b < e else e))
    i, j = n, m
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        cand = [(D[i - 1][j - 1], i - 1, j - 1), (D[i - 1][j], i - 1, j), (D[i][j - 1], i, j - 1)]
        _, i, j = min(cand, key=lambda t: t[0])
        path.append((i - 1, j - 1))
    path.reverse()
    return math.sqrt(D[n][m] / len(path)), path


def _zn(x: np.ndarray) -> np.ndarray | None:
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 0 else None


def dtw_windows(duA: np.ndarray, duB: np.ndarray, live: np.ndarray, win: int = WIN, band: int = BAND) -> pd.DataFrame:
    """One row per complete window w (bars [w win, (w+1) win)): valid, DTW distance, median local lag (> 0 = B leads),
    Euclidean distance (z-normalised), correlation. Uses only the window's own bars."""
    nw = len(duA) // win
    rows = []
    for w in range(nw):
        s = slice(w * win, (w + 1) * win)
        a, b, lv = duA[s], duB[s], live[s]
        ok = np.isfinite(a) & np.isfinite(b)
        za = _zn(np.nan_to_num(a)) if ok.all() else None
        zb = _zn(np.nan_to_num(b)) if ok.all() else None
        if lv.mean() < MIN_LIVE or za is None or zb is None:
            rows.append((w, False, np.nan, np.nan, np.nan, np.nan))
            continue
        dist, path = dtw_band(za, zb, band)
        lag = float(np.median([i - j for i, j in path]))
        rows.append((w, True, dist, lag, float(np.sqrt(np.mean((za - zb) ** 2))), float(np.mean(za * zb))))
    return pd.DataFrame(rows, columns=["w", "valid", "dtw", "lag", "euc", "corr"])


def dtw_features(W: pd.DataFrame, n: int, win: int = WIN) -> dict[str, np.ndarray]:
    """Per bar: the lag of the last CLOSED window and the stability flag (last STAB_N closed windows valid, lag range <=
    STAB_RANGE). Bars of window w only see windows <= w - 1."""
    lag = W.lag.to_numpy(float)
    valid = W.valid.to_numpy(bool)
    nw = len(W)
    stable_w = np.zeros(nw, bool)
    for w in range(STAB_N, nw + 1):
        blk = slice(w - STAB_N, w)
        if valid[blk].all():
            stable_w[w - 1] = (np.nanmax(lag[blk]) - np.nanmin(lag[blk])) <= STAB_RANGE
    wbar = np.arange(n) // win  # window of each bar
    prev = wbar - 1
    okp = (prev >= 0) & (prev < nw)
    lag_bar = np.full(n, np.nan)
    stab_bar = np.zeros(n, bool)
    lag_bar[okp] = lag[prev[okp]]
    stab_bar[okp] = stable_w[prev[okp]]
    return {"lag": lag_bar, "stable": stab_bar}


def train_lag(W: pd.DataFrame, train: np.ndarray, win: int = WIN) -> float:
    """Median DTW lag over the valid windows lying entirely inside the training mask."""
    nw = len(W)
    inside = train[: nw * win].reshape(nw, win).all(1)
    v = W.lag.to_numpy(float)[inside & W.valid.to_numpy(bool)]
    return float(np.median(v)) if len(v) else 0.0


def with_hedge(p: C.Panel, beta: float) -> C.Panel:
    q = copy.copy(p)
    q.hedge = np.full(len(p.idx), -beta)
    return q
