"""INTX shared statistics: DM / NW, Holm, per-timestamp pooling, fc verdicts, multivariate Student-t, Driscoll-Kraay OLS."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import gammaln

from ai_trader.research.intx_data import CUT_MS, OUT

SEGS = ("llm_in_sample", "clean_holdout")


def nw_lag(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def nw_se(x: np.ndarray, lag: int | None = None) -> tuple[float, float, int]:
    """Mean, NW standard error of the mean (Bartlett), n."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return (float(x.mean()) if n else float("nan"), float("nan"), n)
    L = nw_lag(n) if lag is None else lag
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(L, n - 1) + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean()), float(math.sqrt(max(v, 1e-300) / n)), n


def dm(d: np.ndarray, lag: int | None = None) -> dict[str, float]:
    """DM on a differential series (positive = first model better): mean, NW t, one-sided p (mean > 0), n."""
    m, se, n = nw_se(d, lag)
    t = m / se if se == se and se > 0 else float("nan")
    p = float(stats.norm.sf(t)) if t == t else float("nan")
    return {"mean": m, "t": t, "p_gt": p, "p_lt": (1 - p) if p == p else float("nan"), "n": n}


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN stays NaN, excluded from the family size)."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    idx = np.flatnonzero(ok)
    m = len(idx)
    out = np.full(len(p), np.nan)
    if m == 0:
        return out.tolist()
    order = idx[np.argsort(p[idx])]
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out.tolist()


def pool_ts(ts: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average a differential across symbols per timestamp (clustering by time)."""
    ok = np.isfinite(d)
    ts, d = ts[ok], d[ok]
    if len(ts) == 0:
        return ts, d
    u, inv = np.unique(ts, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv)
    return u, s / c


def seg_mask(ts: np.ndarray) -> dict[str, np.ndarray]:
    return {"llm_in_sample": ts < CUT_MS, "clean_holdout": ts >= CUT_MS}


def fc_verdict(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Common rule "fc". cells: [{"is": dm-dict, "ho": dm-dict}] with positive mean = the stated comparison wins.
    IS supports iff Holm p (gt) < 0.05 in >= half of the cells; contradicts iff Holm p (lt) < 0.05 in >= half;
    holdout supports iff IS supports and the holdout mean > 0 in >= half of the cells; holdout contradicts iff Holm p (lt)
    < 0.05 in >= half of the holdout cells."""
    k = len(cells)
    is_gt = holm([c["is"]["p_gt"] if c.get("is") else np.nan for c in cells])
    is_lt = holm([c["is"]["p_lt"] if c.get("is") else np.nan for c in cells])
    ho_gt = holm([c["ho"]["p_gt"] if c.get("ho") else np.nan for c in cells])
    ho_lt = holm([c["ho"]["p_lt"] if c.get("ho") else np.nan for c in cells])
    for c, a, b, g, h in zip(cells, is_gt, is_lt, ho_gt, ho_lt):
        c["holm_is_gt"], c["holm_is_lt"], c["holm_ho_gt"], c["holm_ho_lt"] = a, b, g, h
    n_is_cells = sum(1 for c in cells if c.get("is"))
    n_ho_cells = sum(1 for c in cells if c.get("ho"))
    win = sum(1 for a in is_gt if a == a and a < 0.05)
    lose = sum(1 for b in is_lt if b == b and b < 0.05)
    ho_pos = sum(1 for c in cells if c.get("ho") and c["ho"]["mean"] > 0)
    ho_lose = sum(1 for h in ho_lt if h == h and h < 0.05)
    ho_win_test = sum(1 for g in ho_gt if g == g and g < 0.05)
    half_is = n_is_cells / 2 if n_is_cells else np.inf
    half_ho = n_ho_cells / 2 if n_ho_cells else np.inf
    v_is = "supports" if win >= half_is else ("contradicts" if lose >= half_is else "inconclusive")
    if n_ho_cells == 0:
        v_ho = "inconclusive"
    elif v_is == "supports" and ho_pos >= half_ho:
        v_ho = "supports"
    elif ho_lose >= half_ho:
        v_ho = "contradicts"
    else:
        v_ho = "inconclusive"
    return {"cells_is": n_is_cells, "cells_ho": n_ho_cells, "is_win_holm": win, "is_lose_holm": lose,
            "ho_positive": ho_pos, "ho_win_holm": ho_win_test, "ho_lose_holm": ho_lose,
            "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho},
            "d7a_holdout_test_pass": bool(n_ho_cells and ho_win_test >= half_ho)}


# ------------------------------------------------------------------ Student-t


def mvt_logpdf(E: np.ndarray, S: np.ndarray, nu: float) -> np.ndarray:
    """Multivariate Student-t log density of residuals E (T x n) with COVARIANCE S (n x n or T x n x n), nu > 2."""
    n = E.shape[1]
    if S.ndim == 2:
        L = np.linalg.cholesky(S)
        sol = np.linalg.solve(L, E.T)
        delta = (sol ** 2).sum(0)
        ld = 2 * np.log(np.diag(L)).sum()
    else:
        sign, ld = np.linalg.slogdet(S)
        delta = np.einsum("ti,ti->t", E, np.linalg.solve(S, E[..., None])[..., 0])
    c = gammaln((nu + n) / 2) - gammaln(nu / 2) - n / 2 * math.log((nu - 2) * math.pi)
    return c - 0.5 * ld - (nu + n) / 2 * np.log1p(delta / (nu - 2))


NU_GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0)


def fit_nu(E: np.ndarray, S: np.ndarray) -> float:
    best, bnu = -np.inf, 30.0
    for nu in NU_GRID:
        ll = float(mvt_logpdf(E, S, nu).sum())
        if ll > best:
            best, bnu = ll, nu
    return bnu


# ------------------------------------------------------------------ OLS with Driscoll-Kraay SEs


def ols_dk(y: np.ndarray, X: np.ndarray, t: np.ndarray, lag: int) -> dict[str, np.ndarray]:
    """Pooled OLS, Driscoll-Kraay covariance: scores x_i e_i summed per timestamp t, Bartlett NW with `lag`."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, t = y[ok], X[ok], t[ok]
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    u, inv = np.unique(t, return_inverse=True)
    G = np.zeros((len(u), X.shape[1]))
    np.add.at(G, inv, X * e[:, None])
    S = G.T @ G
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        C = G[k:].T @ G[:-k]
        S += w * (C + C.T)
    Xi = np.linalg.inv(XtX)
    V = Xi @ S @ Xi
    return {"b": b, "se": np.sqrt(np.diag(V)), "V": V, "n": int(len(y)), "n_t": int(len(u))}


# ------------------------------------------------------------------ IO


def js(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def save_json(name: str, obj: Any) -> Path:
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=js), encoding="utf-8")
    return p


def load_json(name: str) -> Any:
    return json.loads((OUT / name).read_text(encoding="utf-8"))
