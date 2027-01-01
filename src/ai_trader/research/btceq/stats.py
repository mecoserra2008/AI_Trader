"""BTCEQ statistics (frozen at the premise commit).

Session betas from per-day moments: for each usable trade day and session, (n, Sx, Sy, Sxx, Sxy) of the z pairs; the OLS slope
with intercept of y on x pooled over days is (Sxy - Sx Sy / n) / (Sxx - Sx^2 / n). The day-cluster bootstrap redraws trade
days with replacement (both sessions of a day travel together) through one counts matrix W (B x days): the bootstrap moments
are W @ M. lb90 / ub90 = the 5th / 95th percentiles of the bootstrap difference b_cash - b_glob.

Registered rule (premise PS-1(d) decides the lines): t = diff / se (se = sd of the bootstrap differences); pass iff diff > 0,
lb90 > 0 and t > t_pass; contradicts iff ub90 < 0 and t < t_contra; t_pass / t_contra = the max q95 / min q05 of t over the
null worlds (real BTC noise shifted by whole days against the real NQ z's, plus the same with x-linked heteroskedasticity).
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


def day_index(td: np.ndarray) -> tuple[np.ndarray, list[str]]:
    days = sorted(set(td.tolist()))
    pos = {d: i for i, d in enumerate(days)}
    return np.array([pos[d] for d in td], int), days


def moments(di: np.ndarray, nd: int, x: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """(nd, 5): n, Sx, Sy, Sxx, Sxy of rows in mask m per day."""
    M = np.zeros((nd, 5))
    d = di[m]
    xx, yy = x[m], y[m]
    for k, v in enumerate((np.ones(len(d)), xx, yy, xx * xx, xx * yy)):
        M[:, k] = np.bincount(d, weights=v, minlength=nd)
    return M


def beta_of(M: np.ndarray) -> np.ndarray:
    """Slope from summed moments (last axis 5)."""
    n, sx, sy, sxx, sxy = (M[..., k] for k in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)


def corr_of(M: np.ndarray, Syy: np.ndarray) -> float:
    n, sx, sy, sxx, sxy = M
    vx, vy = sxx - sx * sx / n, Syy - sy * sy / n
    return float((sxy - sx * sy / n) / math.sqrt(vx * vy))


def counts(nd: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = np.empty((B, nd))
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, nd, nd), minlength=nd)
    return W


def diff_cell(di: np.ndarray, nd: int, x: np.ndarray, y: np.ndarray, m1: np.ndarray, m2: np.ndarray, W: np.ndarray) -> dict:
    """b1 - b2 (session masks m1, m2) with day-cluster bootstrap percentiles."""
    M1, M2 = moments(di, nd, x, y, m1), moments(di, nd, x, y, m2)
    b1, b2 = float(beta_of(M1.sum(0))), float(beta_of(M2.sum(0)))
    bb1, bb2 = beta_of(W @ M1), beta_of(W @ M2)
    dd = bb1 - bb2
    dd = dd[np.isfinite(dd)]
    return {"b1": b1, "b2": b2, "diff": b1 - b2, "lb90": float(np.percentile(dd, 5)), "ub90": float(np.percentile(dd, 95)),
            "se": float(np.std(dd, ddof=1)), "b1_lb90": float(np.nanpercentile(bb1, 5)), "b1_ub90": float(np.nanpercentile(bb1, 95)),
            "b2_lb90": float(np.nanpercentile(bb2, 5)), "b2_ub90": float(np.nanpercentile(bb2, 95)),
            "n1": int(m1.sum()), "n2": int(m2.sum()), "days": int(nd)}


def rule(c: dict, t_pass: float, t_contra: float) -> tuple[bool, bool]:
    """Registered rule: t = diff / bootstrap se against the calibrated studentized lines (premise PS-1(d))."""
    t = c["diff"] / c["se"]
    p = bool(c["diff"] > 0 and c["lb90"] > 0 and t > t_pass)
    k = bool(c["ub90"] < 0 and t < t_contra)
    return p, k


# ============================================================================ null worlds (PS-1(d))
def shift_lookup(t: np.ndarray, zt: np.ndarray, zv: np.ndarray, s_days: int, lo: int, L: int) -> np.ndarray:
    """BTC z at t - s days, circular inside [lo, lo + L) (NaN when that hour has no z)."""
    tp = t - s_days * C.DAY
    tp = np.where(tp < lo, tp + L, tp)
    k = np.searchsorted(zt, tp)
    k = np.clip(k, 0, len(zt) - 1)
    out = np.where(zt[k] == tp, zv[k], np.nan)
    return out


def worlds(P: dict, zall: dict, W: np.ndarray, shifts: list[int], b0s=C.B0_GRID, deltas=(0.0,), b0_power: float | None = None,
           hetero: bool = False) -> dict:
    """For each shift and each (b0, delta): y* = (b0 + delta 1{cash}) x + e*, e* = BTC z shifted by whole days (real noise);
    with hetero, e* is scaled by sqrt((1 + x^2) / 2) (noise variance rising with the NQ move: a stress variant, since the
    shift makes e* independent of x). OLS is linear, so b0 cancels exactly from diff (the grid is a check, not three nulls).
    Returns arrays of diff, lb90, ub90 keyed 'b0=..|d=..'."""
    di, days = day_index(P["td"])
    nd = len(days)
    lo = int(min(P["t"])) - 40 * C.DAY
    hi = int(max(P["t"])) + C.DAY
    L = int(math.ceil((hi - lo) / C.DAY)) * C.DAY
    mz = (zall["t"] >= lo) & (zall["t"] < lo + L)
    zt, zv = zall["t"][mz], zall["z"][mz]
    cash, glob = P["session"] == "cash", P["session"] == "glob"
    x = P["x"]
    out: dict[str, dict[str, list]] = {}
    combos = [(b, 0.0) for b in b0s] + [((b0_power if b0_power is not None else 0.0), d) for d in deltas if d != 0.0]
    for s in shifts:
        e = shift_lookup(P["t"], zt, zv, s, lo, L)
        ok = np.isfinite(e)
        if hetero:
            e = e * np.sqrt((1.0 + x * x) / 2.0)
        for b0, dl in combos:
            y = (b0 + dl * cash) * x + np.where(ok, e, 0.0)
            c = diff_cell(di, nd, x, y, cash & ok, glob & ok, W)
            k = f"b0={b0:g}|d={dl:g}"
            o = out.setdefault(k, {"diff": [], "lb90": [], "ub90": [], "se": []})
            for f in ("diff", "lb90", "ub90", "se"):
                o[f].append(c[f])
    return {k: {f: np.array(v) for f, v in o.items()} for k, o in out.items()}


def shifts_for(P: dict, max_n: int) -> list[int]:
    span = int((max(P["t"]) - min(P["t"])) // C.DAY) + 40
    cand = list(range(C.SHIFT_MIN_D, span - C.SHIFT_MIN_D))
    if len(cand) <= max_n:
        return cand
    idx = np.linspace(0, len(cand) - 1, max_n).round().astype(int)
    return [cand[i] for i in sorted(set(idx.tolist()))]


# ============================================================================ CORR-L
def fisher(r: float, n: int, factor: float = 1.0, z90: float = 1.6448536269514722) -> tuple[float, float]:
    z = math.atanh(r)
    se = factor / math.sqrt(n - 3)
    return math.tanh(z - z90 * se), math.tanh(z + z90 * se)


def stationary_idx(n: int, block: float, rng) -> np.ndarray:
    idx = np.empty(n, int)
    i = int(rng.integers(n))
    p = 1.0 / block
    for k in range(n):
        idx[k] = i
        i = int(rng.integers(n)) if rng.random() < p else (i + 1) % n
    return idx


def boot_se_ratio(a: np.ndarray, b: np.ndarray, B: int, block: float, seed: int) -> float:
    """Stationary-bootstrap SE of atanh(corr) divided by Fisher's 1 / sqrt(n - 3)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    zs = []
    for _ in range(B):
        ix = stationary_idx(n, block, rng)
        r = np.corrcoef(a[ix], b[ix])[0, 1]
        if np.isfinite(r) and abs(r) < 1:
            zs.append(math.atanh(r))
    return float(np.std(zs, ddof=1) * math.sqrt(n - 3))


def corr_rule(r: float, n: int, ref: float, factor: float) -> tuple[str, float, float]:
    lb, ub = fisher(r, n, factor)
    v = "supports" if lb > ref else ("contradicts" if ub < ref else "inconclusive")
    return v, lb, ub
