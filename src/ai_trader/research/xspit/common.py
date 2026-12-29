"""XSPIT shared pieces: paths, segment dates, inference helpers (Newey-West, Holm, rank transforms, bootstrap)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xspit"
SCRATCH = ROOT / "scratchpad" / "xspit"
DAY = 86_400_000
H = 3_600_000
SEED = 20261229


def day_of(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000) // DAY


CUT = day_of(2026, 7, 1)                 # research.knowledge_cutoff
IS_END = day_of(2026, 6, 24)             # last IS decision day (7d target ends <= 2026-06-30)
IS0_A = day_of(2022, 1, 1)
IS0_B = day_of(2021, 1, 1)
HO_END_A = day_of(2026, 12, 10)
HO_END_B = day_of(2026, 12, 12)


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads(out(name).read_text(encoding="utf-8"))


def nw(x, lag: int) -> dict:
    """Mean, Newey-West (Bartlett) SE / t, one-sided p for mean > 0 (p_gt) and mean < 0 (p_lt); normal reference."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"mean": float(np.mean(x)) if n else float("nan"), "t": float("nan"), "n": n, "se": float("nan"),
                "p_gt": float("nan"), "p_lt": float("nan")}
    m = float(x.mean())
    e = x - m
    lag = int(max(0, min(lag, n - 2)))
    v = float(e @ e) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 1e-300) / n)
    t = m / se
    return {"mean": m, "t": float(t), "n": n, "se": float(se), "p_gt": float(st.norm.sf(t)), "p_lt": float(st.norm.cdf(t))}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((v if (v is not None and np.isfinite(v)) else 1.0, k) for k, v in p.items()))
    m = len(items)
    res, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        res[k] = run
    return res


def rank_z(x: np.ndarray) -> np.ndarray:
    """Cross-sectional rank scaled to mean 0, unit variance (ties averaged); NaN stays NaN."""
    x = np.asarray(x, float)
    out_ = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return out_
    r = st.rankdata(x[ok])
    r = r - r.mean()
    sd = r.std()
    out_[ok] = r / sd if sd > 0 else 0.0
    return out_


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(st.spearmanr(a[ok], b[ok]).statistic)


def boot_spearman(a: np.ndarray, b: np.ndarray, reps: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """Symbol bootstrap 95 % CI of Spearman (indices streamed one replicate at a time)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    rng = np.random.default_rng(seed)
    v = np.empty(reps)
    for i in range(reps):
        ix = rng.integers(0, n, n)
        v[i] = st.spearmanr(a[ix], b[ix]).statistic
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def ols_hc1(y: np.ndarray, x: np.ndarray) -> dict:
    """OLS y = a + b x with HC1 SE on b."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx = np.linalg.inv(X.T @ X)
    beta = xtx @ X.T @ y
    e = y - X @ beta
    meat = (X * e[:, None]).T @ (X * e[:, None])
    v = xtx @ meat @ xtx * n / (n - 2)
    se = float(math.sqrt(v[1, 1]))
    return {"a": float(beta[0]), "b": float(beta[1]), "se_b": se, "ci_b": [float(beta[1] - 1.96 * se), float(beta[1] + 1.96 * se)],
            "n": n, "r2": float(1 - e @ e / ((y - y.mean()) @ (y - y.mean())))}


def ols_cluster(y: np.ndarray, x: np.ndarray, g: np.ndarray) -> dict:
    """OLS y = a + b x with cluster-robust SE (clusters g) on b."""
    y, x, g = np.asarray(y, float), np.asarray(x, float), np.asarray(g)
    ok = np.isfinite(y) & np.isfinite(x)
    y, x, g = y[ok], x[ok], g[ok]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx = np.linalg.inv(X.T @ X)
    beta = xtx @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((2, 2))
    ug = np.unique(g)
    for k in ug:
        m = g == k
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    G = len(ug)
    v = xtx @ meat @ xtx * (G / (G - 1)) * ((n - 1) / (n - 2))
    se = float(math.sqrt(v[1, 1]))
    return {"a": float(beta[0]), "b": float(beta[1]), "se_b": se, "ci_b": [float(beta[1] - 1.96 * se), float(beta[1] + 1.96 * se)],
            "n": n, "clusters": G}
