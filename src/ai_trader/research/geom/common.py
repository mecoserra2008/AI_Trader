"""Shared GEOM helpers: paths, segment split, clustered means, offset logit with a CR1 cluster sandwich."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import special, stats

CUT = datetime(2026, 7, 1, tzinfo=UTC)
CUT_US = int(CUT.timestamp() * 1_000_000)
CUT_MS = CUT_US // 1000
DAY_US = 86_400_000_000


def out_dir(*parts: str) -> Path:
    from ai_trader.core.config import load

    p = load().root / "data" / "research" / "geom"
    p = p.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump(name: str, obj) -> Path:
    p = out_dir("results") / name
    p.write_text(json.dumps(obj, indent=1, default=_j), encoding="utf-8")
    return p


def _j(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def clustered_mean(x: np.ndarray, cl: np.ndarray) -> dict:
    """Mean of x with a CR1 standard error clustered by `cl` (one-sided p for > 0 and for < 0)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, cl = x[ok], np.asarray(cl)[ok]
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "se": None, "z": None, "p_gt": None, "p_lt": None, "clusters": 0}
    m = x.mean()
    _, inv = np.unique(cl, return_inverse=True)
    G = inv.max() + 1
    s = np.bincount(inv, weights=x - m, minlength=G)
    var = (s @ s) / n**2 * G / max(G - 1, 1)
    se = math.sqrt(var) if var > 0 else float("nan")
    z = m / se if se and np.isfinite(se) and se > 0 else float("nan")
    return {"n": int(n), "mean": float(m), "se": se, "z": z, "p_gt": float(stats.norm.sf(z)) if np.isfinite(z) else None,
            "p_lt": float(stats.norm.cdf(z)) if np.isfinite(z) else None, "clusters": int(G)}


def logit_cluster(X: np.ndarray, y: np.ndarray, cl: np.ndarray, off: np.ndarray | None = None, iters: int = 50) -> dict:
    """Newton logit (optional offset) with a CR1 cluster-robust covariance. Returns beta, se, z."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    off = np.zeros(n) if off is None else np.asarray(off, float)
    b = np.zeros(k)
    for _ in range(iters):
        eta = np.clip(off + X @ b, -30, 30)
        p = special.expit(eta)
        W = p * (1 - p)
        H = (X * W[:, None]).T @ X + 1e-9 * np.eye(k)
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    eta = np.clip(off + X @ b, -30, 30)
    p = special.expit(eta)
    W = p * (1 - p)
    Hinv = np.linalg.inv((X * W[:, None]).T @ X + 1e-9 * np.eye(k))
    _, inv = np.unique(np.asarray(cl), return_inverse=True)
    G = inv.max() + 1
    S = np.zeros((G, k))
    np.add.at(S, inv, X * (y - p)[:, None])
    V = Hinv @ (S.T @ S) @ Hinv * (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return {"beta": b, "se": se, "z": b / np.where(se > 0, se, np.nan), "n": int(n), "clusters": int(G),
            "ll": float(np.sum(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))}


def emp_p(obs: float, null: np.ndarray, upper: bool = True) -> float | None:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or len(null) == 0:
        return None
    k = int(np.sum(null >= obs)) if upper else int(np.sum(null <= obs))
    return (1 + k) / (1 + len(null))


def rel_is(p_claim: float | None, p_opp: float | None, alpha: float = 0.05) -> str:
    if p_claim is not None and p_claim < alpha:
        return "supports"
    if p_opp is not None and p_opp < alpha:
        return "contradicts"
    return "inconclusive"


def mde(se: float | None, alpha: float = 0.05, power: float = 0.8) -> float | None:
    if se is None or not np.isfinite(se):
        return None
    return float((stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) * se)
