"""CRYUP statistics (frozen at the premise commit; unit-tested in tests/test_cryup.py).

MEC-CRYEQ-UP
  D_up = (#up - #down) / n over the era's BTC up-stress days (up: z_Q >= +1, down: z_Q <= -1).
  Episode-cluster bootstrap (the parent's: up-stress days within 3 calendar days form one episode, episodes resampled, B draws);
  the ideation's day bootstrap (each day its own cluster) is reported beside it.
  Shift null (the real design, no BTC link): the era's up-stress flags are rolled circularly by every offset in
  [SHIFT_MIN, n - SHIFT_MIN] over the era's paired days; the pseudo up-stress days are the rolled flags that land on days that are
  neither up- nor down-stress days (ordinary days; `excl`); D_up over each pseudo set (>= 5 days). The parent-style null (pseudo
  days on any non-up-stress day, down-stress days included) is reported.
  Calibrated rule: pass iff D_up > 0, episode lb90 > 0 and D_up > the shift null's q95; contradict iff episode ub90 < 0.
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.cryeq import stats as SQ

from . import common as C

d_stat = SQ.d_stat          # (sum(a) - sum(b)) / n  with a = up, b = down here
boot_d = SQ.boot_d          # cluster bootstrap of (sum a - sum b) / n


def shift_null(f: np.ndarray, a: np.ndarray, b: np.ndarray, excl: np.ndarray | None = None, min_shift: int = C.SHIFT_MIN,
               min_n: int = 5) -> np.ndarray:
    """(sum a - sum b) / c over every circular offset's pseudo set: rolled flags on days with ~f (and ~excl)."""
    f = np.asarray(f, bool)
    n = len(f)
    keep = ~f if excl is None else (~f & ~np.asarray(excl, bool))
    av, bv = np.asarray(a, float), np.asarray(b, float)
    out = []
    for k in range(min_shift, n - min_shift + 1):
        g = np.roll(f, k) & keep
        c = int(g.sum())
        if c >= min_n:
            out.append(float((av[g].sum() - bv[g].sum()) / c))
    return np.array(out)


def shift_sets(f: np.ndarray, excl: np.ndarray | None = None, min_shift: int = C.SHIFT_MIN, min_n: int = 5) -> list[np.ndarray]:
    f = np.asarray(f, bool)
    n = len(f)
    keep = ~f if excl is None else (~f & ~np.asarray(excl, bool))
    out = []
    for k in range(min_shift, n - min_shift + 1):
        g = np.roll(f, k) & keep
        if int(g.sum()) >= min_n:
            out.append(g)
    return out


def up_rule(d: float, lb90: float, ub90: float, q95_null: float) -> tuple[bool, bool]:
    ok = bool(np.isfinite(d) and d > 0 and np.isfinite(lb90) and lb90 > 0 and np.isfinite(q95_null) and d > q95_null)
    contra = bool(np.isfinite(ub90) and ub90 < 0)
    return ok, contra


def _q(x: np.ndarray, q: float) -> float:
    return float(np.nanquantile(x, q)) if np.isfinite(x).any() else float("nan")


def up_cell(days: list[str], f: np.ndarray, excl: np.ndarray, up: np.ndarray, down: np.ndarray, seed: int, B: int = C.N_BOOT) -> dict:
    """The registered statistic of one era from its paired days (all NYSE-paired days of the era, in date order).
    f = up-stress flags, excl = down-stress flags, up / down = the ETF's tail flags."""
    f = np.asarray(f, bool)
    excl = np.asarray(excl, bool)
    up, down = np.asarray(up, bool), np.asarray(down, bool)
    sd = [d for d, x in zip(days, f, strict=True) if x]
    a, b = up[f], down[f]
    n = int(f.sum())
    ep = C.episodes(sd)
    d = d_stat(a, b)
    bt = boot_d(a, b, ep, B, seed) if n else np.full(B, np.nan)
    btd = boot_d(a, b, np.arange(n), B, seed + 1) if n else np.full(B, np.nan)
    nul = shift_null(f, up, down, excl)
    nul_p = shift_null(f, up, down, None)
    lb, ub = _q(bt, 0.05), _q(bt, 0.95)
    q95 = float(np.quantile(nul, 0.95)) if len(nul) else float("nan")
    ok, contra = up_rule(d, lb, ub, q95)
    ordinary = ~f & ~excl
    return {"n_days": len(days), "n_stress": n, "episodes": int(ep.max() + 1) if len(ep) else 0, "up": int(a.sum()), "down": int(b.sum()),
            "D_up": d, "lb90": lb, "ub90": ub, "lb90_day": _q(btd, 0.05), "ub90_day": _q(btd, 0.95),
            "null_q05": float(np.quantile(nul, 0.05)) if len(nul) else None, "null_q50": float(np.quantile(nul, 0.5)) if len(nul) else None,
            "null_q95": q95, "null_n": len(nul), "p_shift": float((np.sum(nul >= d) + 1) / (len(nul) + 1)) if len(nul) else None,
            "null_parent_q50": float(np.quantile(nul_p, 0.5)) if len(nul_p) else None, "null_parent_q95": float(np.quantile(nul_p, 0.95)) if len(nul_p) else None,
            "p_boot": float(np.mean(bt <= 0)) if np.isfinite(bt).any() else None,
            "D_up_ordinary": d_stat(up[ordinary], down[ordinary]), "D_up_downstress": d_stat(up[excl], down[excl]) if excl.any() else None,
            "pass_day_rule": bool(np.isfinite(d) and d > 0 and np.isfinite(_q(btd, 0.05)) and _q(btd, 0.05) > 0),
            "pass": ok, "contra": contra}
