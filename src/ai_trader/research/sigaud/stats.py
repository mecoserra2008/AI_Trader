"""SIGAUD statistics (frozen at the premise commit): partial Spearman with a coin-permutation p and a Fisher companion,
the stationary day bootstrap of a ratio of sums, Newey-West, Christoffersen's independence LR, Holm, Sidak, the two-part
verdict logic."""

from __future__ import annotations

import math

import numpy as np

from .common import SEED

N_BOOT = 2_000
N_PERM = 10_000
MEAN_BLOCK_D = 3          # stationary bootstrap mean block (days) for AUD-XSV3-Q90
MEAN_BLOCK_Y = 7          # ... for AUD-SIG-YOUNG
NW_LAG_Y = 7


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank)."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(1, len(x) + 1)
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return None
    ra, rb = rankdata(a[m]), rankdata(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def residualise(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS residuals of y on [1, X] (cross-section)."""
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def perm_p(r1: np.ndarray, r2: np.ndarray, rho: float, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """One-sided p of rho > 0: (1 + #{rho(r1, permuted r2) >= rho}) / (n_perm + 1), on ranks."""
    rng = np.random.default_rng(seed)
    a, b = rankdata(r1), rankdata(r2)
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    n = len(a)
    ge = 0
    for _ in range(n_perm):
        if float(np.dot(a, b[rng.permutation(n)]) / n) >= rho - 1e-12:
            ge += 1
    return (1 + ge) / (n_perm + 1)


def fisher(rho: float, n: int, k: int, target: float) -> dict:
    """Fisher z companion for a (partial) Spearman with k controls: SE = sqrt(1.06 / (n - 3 - k)). p_pos = P(rho <= 0),
    p_lt = one-sided p of rho < target (contradiction test), 95 % one-sided bounds."""
    if rho is None or n - 3 - k <= 0:
        return {"se_z": None, "p_pos": None, "p_lt": None, "lb95": None, "ub95": None}
    se = math.sqrt(1.06 / (n - 3 - k))
    z = math.atanh(max(min(rho, 0.999999), -0.999999))
    return {"se_z": se, "p_pos": norm_sf(z / se), "p_lt": norm_sf((math.atanh(target) - z) / se),
            "lb95": math.tanh(z - 1.6449 * se), "ub95": math.tanh(z + 1.6449 * se), "ci90": [math.tanh(z - 1.6449 * se), math.tanh(z + 1.6449 * se)]}


def partial_spearman(b1: np.ndarray, X1: np.ndarray, b2: np.ndarray, X2: np.ndarray, target: float = 0.2, n_perm: int = N_PERM,
                     seed: int = SEED) -> dict:
    """Spearman across coins of the half-1 and half-2 residuals of b on [1, controls of that half]."""
    n = len(b1)
    if n < 10:
        return {"n": n, "rho": None, "p_perm": None, "pass": False, "fail": False}
    r1, r2 = residualise(b1, X1), residualise(b2, X2)
    rho = spearman(r1, r2)
    if rho is None:
        return {"n": n, "rho": None, "p_perm": None, "pass": False, "fail": False}
    pp = perm_p(r1, r2, rho, n_perm, seed)
    f = fisher(rho, n, X1.shape[1], target)
    return {"n": n, "rho": rho, "p_perm": pp, "fisher": f, "raw_rho": spearman(b1, b2),
            "pass": bool(pp < 0.05 and rho >= target), "fail": bool(f["p_lt"] is not None and f["p_lt"] < 0.05)}


# ------------------------------------------------------------------------------------- stationary day bootstrap
def stationary_index(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One stationary-bootstrap draw (Politis-Romano) of n indices on a circle."""
    out = np.empty(n, np.int64)
    p = 1.0 / mean_block
    i = int(rng.integers(n))
    for k in range(n):
        if k > 0 and rng.random() < p:
            i = int(rng.integers(n))
        out[k] = i
        i = (i + 1) % n
    return out


def boot_ratio(num: np.ndarray, den: np.ndarray, mean_block: float, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap draws of sum(num) / sum(den) over days (num, den: per-day totals in day order)."""
    rng = np.random.default_rng(seed)
    n = len(num)
    out = np.empty(n_boot)
    for b in range(n_boot):
        ix = stationary_index(n, mean_block, rng)
        d = den[ix].sum()
        out[b] = num[ix].sum() / d if d > 0 else np.nan
    return out


def day_totals(day: np.ndarray, x: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-day totals of x and of w (counts by default), days sorted."""
    w = np.ones(len(x)) if w is None else w
    u, inv = np.unique(day, return_inverse=True)
    return u, np.bincount(inv, weights=x, minlength=len(u)), np.bincount(inv, weights=w, minlength=len(u))


def cluster_se_mean(day: np.ndarray, x: np.ndarray) -> float | None:
    """CR1 day-cluster SE of the pooled mean of x."""
    u, s, n = day_totals(day, x)
    G, N = len(u), len(x)
    if G < 2 or N == 0:
        return None
    m = s.sum() / N
    e = s - n * m
    return float(math.sqrt(G / (G - 1) * np.sum(e ** 2)) / N)


def nw_se(x: np.ndarray, lag: int) -> float | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lag + 3:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * float(e[j:] @ e[:-j]) / n
    return math.sqrt(max(s, 0.0) / n)


def christoffersen(seqs: list[np.ndarray]) -> dict:
    """Pooled Markov independence LR over 0/1 hit sequences (consecutive windows only)."""
    n = np.zeros((2, 2))
    for s in seqs:
        s = np.asarray(s, np.int64)
        if len(s) < 2:
            continue
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            n[a, b] += np.sum((s[:-1] == a) & (s[1:] == b))
    n00, n01, n10, n11 = n.ravel()
    if n00 + n01 == 0 or n10 + n11 == 0:
        return {"lr": None, "p": None, "pi01": None, "pi11": None}
    p01, p11 = n01 / (n00 + n01), n11 / (n10 + n11)
    p = (n01 + n11) / n.sum()

    def ll(k, m, q):
        return (k * math.log(q) if k > 0 else 0.0) + (m * math.log(1 - q) if m > 0 else 0.0)
    lr = -2 * (ll(n01 + n11, n00 + n10, p) - ll(n01, n00, p01) - ll(n11, n10, p11))
    return {"lr": lr, "p": math.erfc(math.sqrt(max(lr, 0) / 2)), "pi01": p01, "pi11": p11, "transitions": n.astype(int).tolist()}


# ---------------------------------------------------------------------------------------------------- rules
def share_rule(y: np.ndarray, day: np.ndarray, h0: float = 0.10, target: float = 0.13, mean_block: float = MEAN_BLOCK_D,
               n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """AUD-XSV3-Q90: exceedance share e = mean(y) over token-windows. Pass iff lb95 > h0, e >= target and p < 0.05;
    fail iff ub95 < target. Stationary day bootstrap (one-sided 95 % bounds = 5 / 95 % quantiles of e*), p = (1 +
    #{e* - e >= e - h0}) / (B + 1); analytic companion: binomial with the day-cluster design effect (CR1 SE), normal p."""
    y, day = np.asarray(y, float), np.asarray(day)
    m = np.isfinite(y)
    y, day = y[m], day[m]
    if len(y) == 0:
        return {"n": 0, "e": None, "pass": False, "fail": False}
    e = float(y.mean())
    _, s, n = day_totals(day, y)
    bs = boot_ratio(s, n, mean_block, n_boot, seed)
    bs = bs[np.isfinite(bs)]
    lb, ub = float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))
    p = (1 + int(np.sum(bs - e >= e - h0))) / (len(bs) + 1)
    se = cluster_se_mean(day, y)
    se_bin = math.sqrt(e * (1 - e) / len(y)) if 0 < e < 1 else None
    return {"n": int(len(y)), "days": int(len(s)), "e": e, "lb95": lb, "ub95": ub, "p": p, "se_cluster": se,
            "deff": (se / se_bin) ** 2 if se and se_bin else None, "p_an": norm_sf((e - h0) / se) if se else None,
            "pass": bool(lb > h0 and e >= target and p < 0.05), "fail": bool(ub < target)}


def mean_rule(d: np.ndarray, day: np.ndarray, mean_block: float = MEAN_BLOCK_Y, lag: int = NW_LAG_Y, n_boot: int = N_BOOT,
              seed: int = SEED) -> dict:
    """AUD-SIG-YOUNG: mean of the loss differential d over coin-origins. Pass iff p_pos < 0.05 and mean > 0; fail iff
    p_neg < 0.05. Stationary day bootstrap of sum(d) / n; analytic companion: Newey-West t on the daily mean series."""
    d, day = np.asarray(d, float), np.asarray(day)
    m = np.isfinite(d)
    d, day = d[m], day[m]
    if len(d) == 0:
        return {"n": 0, "mean": None, "pass": False, "fail": False}
    mu = float(d.mean())
    _, s, n = day_totals(day, d)
    bs = boot_ratio(s, n, mean_block, n_boot, seed)
    bs = bs[np.isfinite(bs)]
    p_pos = (1 + int(np.sum(bs - mu >= mu))) / (len(bs) + 1)
    p_neg = (1 + int(np.sum(bs - mu <= mu))) / (len(bs) + 1)
    dm = s / n
    se = nw_se(dm, lag)
    t = float(dm.mean() / se) if se else None
    return {"n": int(len(d)), "days": int(len(s)), "coins": None, "mean": mu, "lb95": float(np.quantile(bs, 0.05)),
            "ub95": float(np.quantile(bs, 0.95)), "p_pos": p_pos, "p_neg": p_neg, "daily_mean": float(dm.mean()), "nw_t": t,
            "p_an": norm_sf(t) if t is not None else None, "p_an_neg": norm_sf(-t) if t is not None else None,
            "pass": bool(p_pos < 0.05 and mu > 0), "fail": bool(p_neg < 0.05)}


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """A supports iff it passes, contradicts iff it fails; B supports iff A supports and B passes, contradicts iff B
    fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None)
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sidak(p, n: int):
    return None if p is None else float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))
