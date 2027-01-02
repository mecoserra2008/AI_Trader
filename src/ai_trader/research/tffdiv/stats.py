"""TFFDIV statistics (pure; unit-tested): the rule's mean net vol-standardised return per active trade by cell, a bare HAC t
(Bartlett, lag = hold in weeks, over active trades in report order) for the size census only, joint AAFT surrogates of two
series with shared phases, and the registered verdicts. AAFT / Newey-West come from TFFBTC's frozen stats."""

from __future__ import annotations

import numpy as np

from ai_trader.research.tffbtc.stats import aaft, nw_ols  # noqa: F401  (frozen, re-exported)

from . import common as C


def cell(net: np.ndarray, pos: np.ndarray, lag: int = C.H_WEEKS, lines: dict | None = None) -> dict:
    """Mean of net over active rows (pos != 0), bare HAC t of that mean; with lines, pass iff m > pass, contra iff m < contra."""
    a = np.asarray(pos) != 0
    x = np.asarray(net, float)[a]
    n = int(len(x))
    out = {"n": n, "n_long": int(np.sum(np.asarray(pos) > 0)), "n_short": int(np.sum(np.asarray(pos) < 0))}
    if n < 3:
        return out | {"m": None}
    m = float(np.mean(x))
    b, se = nw_ols(np.ones((n, 1)), x, min(lag, n - 1))
    t = float(b[0] / se[0]) if se[0] > 0 else float("nan")
    out |= {"m": m, "sd": float(np.std(x, ddof=1)), "t_hac": t, "pass_bare": bool(t > 1.645), "contra_bare": bool(t < -1.645)}
    if lines is not None:
        out["pass"] = bool(m > lines["pass"])
        out["contra"] = bool(m < lines["contra"])
    return out


def cells(net: np.ndarray, pos: np.ndarray, seg: np.ndarray, lines: dict | None = None, lag: int = C.H_WEEKS) -> dict:
    """Pooled IS and period cells (rows already restricted to IS)."""
    L = lines or {}
    out = {"pooled": cell(net, pos, lag, L.get("pooled"))}
    for k in C.PERIODS:
        m = seg == k
        out[k] = cell(net[m], pos[m], lag, L.get(k))
    return out


def is_verdict(cl: dict, key_pass: str = "pass", key_contra: str = "contra") -> str:
    """supports iff the pooled cell passes (>= 100 active trades) and no period (>= 20) is below its contradiction line;
    contradicts iff the pooled cell is below its contradiction line; inconclusive otherwise."""
    po = cl["pooled"]
    if po.get("m") is None or po["n"] < C.MIN_N["pooled"]:
        return "inconclusive"
    per = [cl[k] for k in C.PERIODS if cl[k].get("m") is not None and cl[k]["n"] >= C.MIN_N["period"]]
    if po.get(key_pass) and not any(c.get(key_contra) for c in per):
        return "supports"
    if po.get(key_contra):
        return "contradicts"
    return "inconclusive"


def ho_verdict(v_is: str, h: dict) -> str:
    ok = h.get("m") is not None and h["n"] >= C.MIN_N["HO"]
    if v_is == "supports" and ok and h.get("pass"):
        return "supports"
    if ok and h.get("contra"):
        return "contradicts"
    return "inconclusive"


def aaft_joint(X: np.ndarray, rng) -> np.ndarray:
    """Multivariate AAFT: each column Gaussianised by rank, one random phase vector added to all columns (keeps the
    cross-spectrum), inverted and mapped back onto each column's sorted values. X is (n, k) without NaN."""
    X = np.asarray(X, float)
    n, k = X.shape
    G = np.empty_like(X)
    for j in range(k):
        G[:, j] = np.sort(rng.standard_normal(n))[np.argsort(np.argsort(X[:, j]))]
    F = np.fft.rfft(G, axis=0)
    ph = rng.uniform(0, 2 * np.pi, F.shape[0])
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    S = np.fft.irfft(F * np.exp(1j * ph)[:, None], n, axis=0)
    out = np.empty_like(X)
    for j in range(k):
        out[:, j] = np.sort(X[:, j])[np.argsort(np.argsort(S[:, j]))]
    return out


def shift13(n: int, k: int, rng, lo: int = C.SHIFT_MIN) -> np.ndarray:
    """Circular-shift offsets that are multiples of 13 reports in [lo, n - lo] (keeps the quarterly roll phase)."""
    pool = np.arange(lo, n - lo + 1)
    pool = pool[pool % 13 == 0]
    if len(pool) == 0:
        return np.array([], dtype=int)
    return pool if len(pool) <= k else rng.choice(pool, size=k, replace=False)


def q(a, p: float) -> float:
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)])
    return float(np.quantile(a, p)) if len(a) else float("nan")


def p_cal(m: float, null_ms) -> float | None:
    """Calibrated one-sided p: share of the pooled null worlds (all families) with a mean at or above m."""
    a = np.asarray([v for v in null_ms if v is not None and np.isfinite(v)])
    if not C.finite(m) or not len(a):
        return None
    return float((1 + np.sum(a >= m)) / (1 + len(a)))
