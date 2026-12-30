"""CRYEQ statistics (frozen at the premise commit; unit-tested in tests/test_cryeq.py).

MEC-CRYEQ-STRESS
  D = (#down - #up) / n over the era's stress days (down: z_Q <= -1, up: z_Q >= +1).
  Episode-cluster bootstrap: stress days within EPISODE_GAP calendar days form one episode; episodes are resampled with
  replacement (B draws), D* = sum(down - up) / sum(n) over the drawn episodes; lb90 / ub90 = the 5 % / 95 % quantiles.
  Shift null (the real design, no BTC link): the era's stress flags are rolled circularly by every offset in [SHIFT_MIN, n - SHIFT_MIN]
  over the era's paired days; the pseudo stress days are the rolled flags that land on NON-stress days (actual stress days are
  never used by the null); D over each pseudo set. It keeps the stress clustering and QQQ's own asymmetry and vol clustering.
  Calibrated rule (registered): pass iff D > 0, lb90 > 0 and D > the shift null's q95; contradict iff ub90 < 0.

MEC-TFPERP-WKBTC
  beta_w = OLS slope (with intercept) of the perp's hourly log return on BTCUSDT's over the window's hours in the segment;
  Delta = beta_weekend - beta_off. Week-cluster bootstrap (WK_NBOOT draws; clusters = common.week_key: a weekend and the
  following overnight sessions), lb90 / ub90 = 5 % / 95 % quantiles of Delta*. Pass iff Delta > WK_DELTA and lb90 > 0;
  contradict iff ub90 < 0.
"""

from __future__ import annotations

import numpy as np

from . import common as C


# ============================================================================ stress asymmetry
def d_stat(down: np.ndarray, up: np.ndarray) -> float:
    n = len(down)
    return float((np.sum(down) - np.sum(up)) / n) if n else float("nan")


def episode_sums(down: np.ndarray, up: np.ndarray, ep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = int(ep.max()) + 1 if len(ep) else 0
    s = np.zeros(k)
    m = np.zeros(k)
    np.add.at(s, ep, np.asarray(down, float) - np.asarray(up, float))
    np.add.at(m, ep, 1.0)
    return s, m


def boot_d(down: np.ndarray, up: np.ndarray, ep: np.ndarray, B: int, seed: int) -> np.ndarray:
    s, m = episode_sums(down, up, ep)
    k = len(s)
    if k < 2:
        return np.full(B, np.nan)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    step = 2000
    for a in range(0, B, step):
        b = min(B, a + step)
        cnt = rng.multinomial(k, np.full(k, 1.0 / k), size=b - a).astype(float)
        out[a:b] = (cnt @ s) / (cnt @ m)
    return out


def shift_null(stress: np.ndarray, down: np.ndarray, up: np.ndarray, min_shift: int = C.SHIFT_MIN, min_n: int = 5) -> np.ndarray:
    """D over every circular offset's pseudo stress set (rolled flags on non-stress days only)."""
    f = np.asarray(stress, bool)
    n = len(f)
    dn, upv = np.asarray(down, float), np.asarray(up, float)
    out = []
    for k in range(min_shift, n - min_shift + 1):
        g = np.roll(f, k) & ~f
        c = int(g.sum())
        if c >= min_n:
            out.append(float((dn[g].sum() - upv[g].sum()) / c))
    return np.array(out)


def shift_sets(stress: np.ndarray, min_shift: int = C.SHIFT_MIN, min_n: int = 5) -> list[np.ndarray]:
    f = np.asarray(stress, bool)
    n = len(f)
    return [np.roll(f, k) & ~f for k in range(min_shift, n - min_shift + 1) if int((np.roll(f, k) & ~f).sum()) >= min_n]


def stress_rule(d: float, lb90: float, ub90: float, q95_null: float) -> tuple[bool, bool]:
    ok = bool(np.isfinite(d) and d > 0 and np.isfinite(lb90) and lb90 > 0 and np.isfinite(q95_null) and d > q95_null)
    contra = bool(np.isfinite(ub90) and ub90 < 0)
    return ok, contra


def stress_cell(days: list[str], stress: np.ndarray, down: np.ndarray, up: np.ndarray, seed: int, B: int = C.N_BOOT) -> dict:
    """The registered statistic of one era from its paired days (all NYSE-paired days of the era, in date order)."""
    f = np.asarray(stress, bool)
    sd = [d for d, x in zip(days, f, strict=True) if x]
    dn, upv = np.asarray(down, bool)[f], np.asarray(up, bool)[f]
    ep = C.episodes(sd)
    d = d_stat(dn, upv)
    bt = boot_d(dn, upv, ep, B, seed)
    nul = shift_null(f, down, up)
    lb, ub = (float(np.nanquantile(bt, 0.05)), float(np.nanquantile(bt, 0.95))) if np.isfinite(bt).any() else (float("nan"), float("nan"))
    q95 = float(np.quantile(nul, 0.95)) if len(nul) else float("nan")
    ok, contra = stress_rule(d, lb, ub, q95)
    nondays = ~f
    return {"n_days": len(days), "n_stress": int(f.sum()), "episodes": int(ep.max() + 1) if len(ep) else 0, "down": int(dn.sum()), "up": int(upv.sum()),
            "D": d, "lb90": lb, "ub90": ub, "null_q05": float(np.quantile(nul, 0.05)) if len(nul) else None, "null_q50": float(np.quantile(nul, 0.5)) if len(nul) else None,
            "null_q95": q95, "null_n": len(nul), "p_shift": float((np.sum(nul >= d) + 1) / (len(nul) + 1)) if len(nul) else None,
            "p_boot": float(np.mean(bt <= 0)) if np.isfinite(bt).any() else None,
            "D_nonstress": d_stat(np.asarray(down, bool)[nondays], np.asarray(up, bool)[nondays]),
            "pass": ok, "contra": contra}


# ============================================================================ weekend beta
def ols_beta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    xm, ym = x.mean(), y.mean()
    v = np.sum((x - xm) ** 2)
    return float(np.sum((x - xm) * (y - ym)) / v) if v > 0 else float("nan")


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def cluster_moments(x: np.ndarray, y: np.ndarray, cl: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Per cluster key: [n, Sx, Sy, Sxx, Sxy] (rows in the order of keys)."""
    pos = {int(k): i for i, k in enumerate(keys)}
    M = np.zeros((len(keys), 5))
    ii = np.array([pos[int(c)] for c in cl], np.int64)
    for j, v in enumerate((np.ones_like(x), x, y, x * x, x * y)):
        np.add.at(M[:, j], ii, v)
    return M


def beta_from_moments(M: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, sxy = (M[..., j] for j in range(5))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)


def wk_cell(x: np.ndarray, y: np.ndarray, win: np.ndarray, week: np.ndarray, seed: int, B: int = C.WK_NBOOT) -> dict:
    """The registered statistic of one segment."""
    a, b = win == "weekend", win == "off"
    bw, bo = ols_beta(x[a], y[a]), ols_beta(x[b], y[b])
    d = bw - bo
    keys = np.unique(week[a | b])
    Mw = cluster_moments(x[a], y[a], week[a], keys)
    Mo = cluster_moments(x[b], y[b], week[b], keys)
    rng = np.random.default_rng(seed)
    k = len(keys)
    if k >= 3:
        cnt = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(float)
        dd = beta_from_moments(cnt @ Mw) - beta_from_moments(cnt @ Mo)
        dd = dd[np.isfinite(dd)]
        lb, ub = float(np.quantile(dd, 0.05)), float(np.quantile(dd, 0.95))
        p = float(np.mean(dd <= 0))
    else:
        lb = ub = p = float("nan")
    ok = bool(np.isfinite(d) and d > C.WK_DELTA and np.isfinite(lb) and lb > 0)
    contra = bool(np.isfinite(ub) and ub < 0)
    return {"beta_weekend": bw, "beta_off": bo, "delta": d, "lb90": lb, "ub90": ub, "p_boot": p, "weeks": int(k), "n_weekend": int(a.sum()), "n_off": int(b.sum()),
            "corr_weekend": corr(x[a], y[a]), "corr_off": corr(x[b], y[b]),
            "btc_var_ratio_wk_off": float(np.var(x[a]) / np.var(x[b])) if b.sum() > 2 and np.var(x[b]) > 0 else None,
            "pass": ok, "contra": contra}
