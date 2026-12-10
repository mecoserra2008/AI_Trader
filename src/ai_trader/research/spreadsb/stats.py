"""SPREADSB small statistics: Newey-West mean test, paired daily differences, Wilcoxon / Holm wrappers."""
from __future__ import annotations

import math

import numpy as np


def nw_t(x: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """Newey-West (Bartlett) t of the mean and its one-sided p (mean > 0)."""
    from scipy.stats import norm

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5 or np.std(x) == 0:
        return float("nan"), float("nan")
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(s, 1e-300) / n)
    t = x.mean() / se
    return float(t), float(1 - norm.cdf(t))


def wilcoxon_greater(d: list[float]) -> dict:
    from scipy.stats import wilcoxon

    d = np.asarray([v for v in d if v is not None and np.isfinite(v)], float)
    nz = d[d != 0]
    out = {"n": int(len(d)), "n_nonzero": int(len(nz)), "median": float(np.median(d)) if len(d) else None,
           "mean": float(np.mean(d)) if len(d) else None, "n_pos": int((d > 0).sum())}
    if len(nz) >= 3:
        out["p"] = float(wilcoxon(nz, alternative="greater").pvalue)
    else:
        out["p"] = None
    return out


def wilcoxon_less(d: list[float]) -> dict:
    out = wilcoxon_greater([-v for v in d if v is not None])
    out["median"] = -out["median"] if out["median"] is not None else None
    out["mean"] = -out["mean"] if out["mean"] is not None else None
    return out


def holm(p: dict[str, float | None]) -> dict[str, float | None]:
    items = [(k, v) for k, v in p.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out = {k: None for k in p}
    run = 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def daily_sums(vals: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(vals)
    ud, inv = np.unique(day[ok], return_inverse=True)
    return ud, np.bincount(inv, vals[ok], len(ud))
