"""CORR common: constants, paths, realised correlation, DM / IUT tests, verdicts, MCS, multiple testing, stationarity.

Registered: research/hypotheses_pending/CORR.yaml (bbbbc9e). Pure functions, no lake writes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "corr"
HOUR_MS = 3_600_000
DAY_MS = 86_400_000

# --- registered constants (block CORR) ---
WINSOR = 6.0
EWMA_LAM = 0.97
MIN_MEMBERS = 6
MIN_BARS = 720
TURN_FLOOR = 10e6
PAIR_FRAC = 0.70
H_FWD = 168
HAR_MIN_ROWS = 180
NW_LAG = 7
EVAL0 = pd.Timestamp("2022-01-01")
IS_LAST = pd.Timestamp("2026-06-24")
HO0 = pd.Timestamp("2026-07-01")
CUT = pd.Timestamp("2026-07-01")
SEED = 20261229
ALPHA = 0.05


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/corr or scratchpad/corr (never data/lake)."""
    p = Path(p).resolve()
    ok = (OUT.resolve() in p.parents) or ((ROOT / "scratchpad" / "corr").resolve() in p.parents)
    if not ok:
        raise SystemExit(f"CORR refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def segment_of(d: pd.Timestamp) -> str:
    if EVAL0 <= d <= IS_LAST:
        return "llm_in_sample"
    if d >= HO0:
        return "clean_holdout"
    return ""


# ====================================================================== realised correlation
def pair_corr(Z: np.ndarray, min_frac: float = PAIR_FRAC) -> np.ndarray:
    """Pairwise-complete Pearson correlation matrix of the columns of Z (rows = hours, NaN = missing). A pair needs
    >= min_frac of the rows in common; otherwise NaN. Diagonal NaN."""
    M = np.isfinite(Z).astype(float)
    X = np.where(M > 0, Z, 0.0)
    n = M.T @ M
    Sx = X.T @ M                  # Sx[i, j] = sum of x_i over rows where i and j present
    Sxx = (X * X).T @ M
    Sxy = X.T @ X
    with np.errstate(invalid="ignore", divide="ignore"):
        num = n * Sxy - Sx * Sx.T
        den = np.sqrt((n * Sxx - Sx ** 2) * (n * Sxx.T - Sx.T ** 2))
        C = num / den
    C[n < min_frac * Z.shape[0]] = np.nan
    np.fill_diagonal(C, np.nan)
    return C


def mean_offdiag(C: np.ndarray) -> float:
    iu = np.triu_indices(C.shape[0], 1)
    v = C[iu]
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def fisher(r):
    return np.arctanh(np.clip(r, -0.999, 0.999))


# ====================================================================== HAC / DM
def nw_var_mean(d: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) long-run variance of the mean of d."""
    d = np.asarray(d, float)
    n = len(d)
    e = d - d.mean()
    s = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return max(s, 1e-300) / n


def dm(l_model: np.ndarray, l_bench: np.ndarray, lag: int = NW_LAG) -> dict:
    """Diebold-Mariano on d = L_model - L_bench; one-sided normal p for mean d < 0 (p_lt) and > 0 (p_gt); HLN t(n-1)."""
    from scipy.stats import norm, t as tdist

    d = np.asarray(l_model, float) - np.asarray(l_bench, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"n": n}
    se = math.sqrt(nw_var_mean(d, lag))
    stat = d.mean() / se
    h = lag + 1
    hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    sh = stat * hln
    return {"n": n, "mean_d": float(d.mean()), "rel": float(d.mean() / np.mean(l_bench)) if np.mean(l_bench) else None,
            "sd_d": float(d.std(ddof=1)), "t": float(stat), "p_lt": float(norm.cdf(stat)), "p_gt": float(1 - norm.cdf(stat)),
            "t_hln": float(sh), "p_lt_hln": float(tdist.cdf(sh, n - 1)), "lag": lag}


def seg_verdict(tests: dict[str, dict], alpha: float = ALPHA) -> dict:
    """Block CORR VERDICT for one segment. tests: benchmark -> dm(model, bench)."""
    if any("t" not in t for t in tests.values()):
        return {"verdict": "inconclusive", "p_iut": None, "reason": "too few origins"}
    p_iut = max(t["p_lt"] for t in tests.values())
    if all(t["mean_d"] < 0 for t in tests.values()) and p_iut < alpha:
        v = "supports"
    elif any(t["mean_d"] > 0 and t["p_gt"] < alpha for t in tests.values()):
        v = "contradicts"
    else:
        v = "inconclusive"
    return {"verdict": v, "p_iut": float(p_iut)}


def overall(is_v: str, ho_v: str) -> str:
    if is_v == ho_v == "supports":
        return "supports"
    if is_v == ho_v == "contradicts":
        return "contradicts"
    return "inconclusive"


# ====================================================================== multiple testing
def bh(p: dict[str, float], q: float = 0.10) -> dict[str, float]:
    ks = sorted(p, key=lambda k: p[k])
    m = len(ks)
    adj, prev = {}, 1.0
    for r, k in reversed(list(enumerate(ks, 1))):
        prev = min(prev, p[k] * m / r)
        adj[k] = float(min(prev, 1.0))
    return adj


def holm(p: dict[str, float]) -> dict[str, float]:
    ks = sorted(p, key=lambda k: p[k])
    m = len(ks)
    adj, run = {}, 0.0
    for r, k in enumerate(ks):
        run = max(run, min(1.0, (m - r) * p[k]))
        adj[k] = float(run)
    return adj


def sidak(p: float, n: int) -> float:
    return float(1 - (1 - p) ** n)


# ====================================================================== MCS (Hansen, Tmax)
def sb_idx(n: int, reps: int, block: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((reps, n), dtype=np.int32)
    p = 1.0 / block
    for r in range(reps):
        st = rng.integers(0, n, size=n)
        nw = rng.random(n) < p
        nw[0] = True
        grp = np.cumsum(nw) - 1
        starts = np.flatnonzero(nw)
        out[r] = (st[starts][grp] + np.arange(n) - starts[grp]) % n
    return out


def mcs(L: dict[str, np.ndarray], alpha: float = 0.10, reps: int = 2000, block: float = 7.0, seed: int = SEED) -> dict:
    """Model confidence set with the Tmax statistic (Hansen, Lunde & Nason 2011); stationary bootstrap. Returns the set
    and each model's MCS p-value."""
    names = list(L)
    X = np.column_stack([np.asarray(L[k], float) for k in names])
    X = X[np.all(np.isfinite(X), axis=1)]
    n = len(X)
    idx = sb_idx(n, reps, block, seed)
    alive = list(range(len(names)))
    pvals = {}
    pmax = 0.0
    while len(alive) > 1:
        Y = X[:, alive]
        dbar_i = Y.mean(0) - Y.mean()                    # model vs the average of the set
        boot = np.stack([Y[i].mean(0) - Y[i].mean() for i in idx])      # reps x m
        var = ((boot - dbar_i) ** 2).mean(0)
        t = dbar_i / np.sqrt(np.maximum(var, 1e-300))
        tb = (boot - dbar_i) / np.sqrt(np.maximum(var, 1e-300))
        Tmax = t.max()
        p = float(np.mean(tb.max(1) >= Tmax))
        pmax = max(pmax, p)
        worst = alive[int(np.argmax(t))]
        pvals[names[worst]] = pmax
        if p >= alpha:
            break
        alive.remove(worst)
    for k in alive:
        pvals.setdefault(names[k], 1.0)
    kept = [k for k in names if pvals[k] >= alpha]          # eliminated models carry MCS p < alpha
    return {"set": kept, "p": pvals, "n": int(n), "alpha": alpha}


# ====================================================================== stationarity
def stationarity(x: np.ndarray) -> dict:
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(x, regression="c", autolag="AIC")
        k = kpss(x, regression="c", nlags="auto")
    fails = bool(a[1] >= 0.05 and k[1] < 0.05)
    return {"adf_p": float(a[1]), "kpss_p": float(k[1]), "fails_both": fails, "n": int(len(x))}


# ====================================================================== OLS
def ols_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A @ beta
    return beta, float(e @ e / max(len(y) - A.shape[1], 1))


def huber_fit(X: np.ndarray, y: np.ndarray, c: float = 1.345, iters: int = 50) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    for _ in range(iters):
        e = y - A @ beta
        s = np.median(np.abs(e - np.median(e))) / 0.6745 or 1e-12
        w = np.minimum(1.0, c * s / np.maximum(np.abs(e), 1e-12))
        sw = np.sqrt(w)
        nb, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        if np.max(np.abs(nb - beta)) < 1e-9:
            beta = nb
            break
        beta = nb
    return beta


def mde_weeks(n_weeks: float) -> float:
    return (1.6449 + 0.8416) / math.sqrt(max(n_weeks, 1))
