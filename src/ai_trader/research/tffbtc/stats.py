"""TFFBTC statistics (pure; unit-tested): OLS slopes with a circular block bootstrap on weekly pairs, amplitude-adjusted
phase-randomised surrogates (AAFT) and circular shifts for the null worlds, Newey-West OLS, and OSA-COTR-BTC's HAR-RS design."""

from __future__ import annotations

import math

import numpy as np

from . import common as C


# ============================================================================ slopes and the circular block bootstrap
def slope(x: np.ndarray, y: np.ndarray) -> float:
    xm = x - x.mean()
    d = float(xm @ xm)
    return float(xm @ (y - y.mean()) / d) if d > 0 else float("nan")


def cbb_index(n: int, block: int, B: int, rng) -> np.ndarray:
    """(B, n) circular block bootstrap indices: ceil(n / block) blocks with uniform starts, wrapped, truncated to n."""
    nb = -(-n // block)
    st = rng.integers(0, n, size=(B, nb))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(B, nb * block)[:, :n]


def slopes_idx(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    X, Y = x[idx], y[idx]
    Xm = X - X.mean(axis=1, keepdims=True)
    d = (Xm * Xm).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Xm * (Y - Y.mean(axis=1, keepdims=True))).sum(axis=1) / d


def nw_slope_t(x: np.ndarray, y: np.ndarray, lag: int = C.NW_LAG) -> float:
    X = np.column_stack([np.ones(len(x)), x])
    b, se = nw_ols(X, y, lag)
    return float(b[1] / se[1]) if se[1] > 0 else float("nan")


def cell(x: np.ndarray, y: np.ndarray, idx: np.ndarray | None = None, seed: int = 0, B: int = C.N_BOOT, lines: dict | None = None) -> dict:
    """Slope of y on x, CBB percentile 90 % interval, se = sd of the draws, t = b / se; with lines, the studentized rule."""
    n = len(x)
    if n < 10:
        return {"n": n, "b": None}
    if idx is None:
        idx = cbb_index(n, C.BLOCK, B, np.random.default_rng(seed))
    b = slope(x, y)
    d = slopes_idx(x, y, idx)
    d = d[np.isfinite(d)]
    lb, ub = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    se = float(np.std(d, ddof=1))
    t = b / se if se > 0 else float("nan")
    out = {"n": n, "b": b, "lb90": lb, "ub90": ub, "se": se, "t": t, "corr": float(np.corrcoef(x, y)[0, 1]),
           "pass_bare": bool(b > 0 and lb > 0), "contra_bare": bool(b < 0 and ub < 0)}
    if lines is not None:
        out["pass"] = bool(out["pass_bare"] and t > lines["pass"])
        out["contra"] = bool(out["contra_bare"] and t < lines["contra"])
    return out


# ============================================================================ MEC-TFFBTC-BASIS cells and rule
def is_cells(x: np.ndarray, y: np.ndarray, seg: np.ndarray, idx: dict, lines: dict | None = None) -> dict:
    out = {"pooled": cell(x, y, idx=idx["pooled"], lines=(lines or {}).get("pooled"))}
    for k in C.PERIODS:
        m = seg == k
        out[k] = cell(x[m], y[m], idx=idx[k], lines=(lines or {}).get(k))
    return out


def is_verdict(cells: dict, key_pass: str = "pass", key_contra: str = "contra") -> str:
    po = cells["pooled"]
    if po.get("b") is None or po["n"] < C.MIN_N["pooled"]:
        return "inconclusive"
    per = [cells[k] for k in C.PERIODS if cells[k].get("b") is not None and cells[k]["n"] >= C.MIN_N["period"]]
    if po.get(key_pass) and not any(c.get(key_contra) for c in per):
        return "supports"
    if po.get(key_contra):
        return "contradicts"
    return "inconclusive"


# ============================================================================ surrogates
def aaft(x: np.ndarray, rng) -> np.ndarray:
    """Amplitude-adjusted Fourier-transform surrogate: a Gaussian series with x's rank order is phase-randomised and mapped back
    onto x's sorted values (keeps the marginal distribution exactly and the spectrum approximately)."""
    n = len(x)
    srt = np.sort(x)
    g = np.sort(rng.standard_normal(n))[np.argsort(np.argsort(x))]
    f = np.fft.rfft(g)
    ph = rng.uniform(0, 2 * np.pi, len(f))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    s = np.fft.irfft(np.abs(f) * np.exp(1j * ph), n)
    return srt[np.argsort(np.argsort(s))]


def shift_offsets(n: int, k: int, rng, lo: int) -> np.ndarray:
    if n - 2 * lo < 1:
        return np.array([], dtype=int)
    pool = np.arange(lo, n - lo + 1)
    return pool if len(pool) <= k else rng.choice(pool, size=k, replace=False)


# ============================================================================ Newey-West OLS
def nw_ols(X: np.ndarray, y: np.ndarray, lag: int = C.NW_LAG) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and Bartlett-kernel HAC standard errors (rows in time order)."""
    XtX = X.T @ X
    inv = np.linalg.pinv(XtX)
    b = inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = inv @ S @ inv
    return b, np.sqrt(np.maximum(np.diag(V), 0))


def t_sf(t: float, df: int) -> float:
    """One-sided upper tail of Student t (df >= 1)."""
    from scipy import stats as ss

    return float(ss.t.sf(t, df))


# ============================================================================ OSA-COTR-BTC design
def cotr_vars(P, s: np.ndarray | None = None, c: np.ndarray | None = None) -> dict:
    """y, controls and c for side s (default the panel's own): RSa = down semivariance if s > 0 else up."""
    s = P["s"].to_numpy(float) if s is None else s
    c = P["c"].to_numpy(float) if c is None else c
    f = P["f"].to_numpy(float)
    fdn, fup, pdn, pup = (P[k].to_numpy(float) for k in ("fdn", "fup", "pdn", "pup"))
    y = np.log(np.where(s > 0, fdn, fup) + f)
    yw = np.log(np.where(s > 0, fup, fdn) + f)
    X = np.column_stack([np.ones(len(s)), (s > 0).astype(float), np.log(np.where(s > 0, pdn, pup) + f),
                         np.log(np.where(s > 0, pup, pdn) + f), P["x_rv7"].to_numpy(float), P["x_rv84"].to_numpy(float)])
    return {"y": y, "yw": yw, "X": X, "c": c}


def cotr_fit(v: dict, lag: int = C.NW_LAG, target: str = "y") -> dict:
    X = np.column_stack([v["X"], v["c"]])
    b, se = nw_ols(X, v[target], lag)
    e0 = v[target] - v["X"] @ np.linalg.lstsq(v["X"], v[target], rcond=None)[0]
    ec = v["c"] - v["X"] @ np.linalg.lstsq(v["X"], v["c"], rcond=None)[0]
    pr = float(np.corrcoef(e0, ec)[0, 1]) if np.std(ec) > 0 else float("nan")
    return {"n": len(v[target]), "beta_c": float(b[-1]), "se": float(se[-1]), "t": float(b[-1] / se[-1]) if se[-1] > 0 else float("nan"),
            "partial_r": pr}


def cotr_ho(v_is: dict, v_ho: dict, lag: int = C.NW_LAG) -> dict:
    """HO test: baseline (without c) fitted on IS; slope of the HO residual on c (NW lag 4), t reference with T - 1 df."""
    bb = np.linalg.lstsq(v_is["X"], v_is["y"], rcond=None)[0]
    e = v_ho["y"] - v_ho["X"] @ bb
    n = len(e)
    if n < 8:
        return {"n": n, "slope": None}
    X = np.column_stack([np.ones(n), v_ho["c"]])
    b, se = nw_ols(X, e, lag)
    t = float(b[1] / se[1]) if se[1] > 0 else float("nan")
    return {"n": n, "slope": float(b[1]), "se": float(se[1]), "t": t, "df": n - 1, "p_one_sided": t_sf(t, n - 1) if math.isfinite(t) else None,
            "base_coef": bb.tolist()}
