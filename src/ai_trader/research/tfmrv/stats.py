"""TFMRV statistics (frozen at the premise commit).

QLIKE per row (sighar.stats.ql: RV/F - ln(RV/F) - 1, rows with RV > 0 and both forecasts finite > 0). d = QL_base - QL_chal
per row (POSITIVE = the challenger better); day means over coins (equal weight per origin day); DM t = mean / Newey-West SE
(Bartlett, lag 7; modelrisk.common.nw_var_mean).

Null families for the lines (computed on the real loss pairs of the segment at run time):
  coin sign-flip: every coin's whole series of d is multiplied by an independent +-1 (the two forecasters' labels swapped per
  coin); keeps the heavy tails, the within-coin serial dependence and the day structure; exact under coin-level exchangeability.
Registered lines (premise amendment): hi = max(coin sign-flip q95, the premise's equal-accuracy q95 for the segment's design),
lo = min(coin sign-flip q05, the premise's equal-accuracy q05). Supports iff t > hi; contradicts iff t < lo.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.tfmrv import common as C


def ql(rv, f):
    from ai_trader.research.sighar.stats import ql as _ql

    return _ql(rv, f)


def valid(rv, *fs) -> np.ndarray:
    ok = np.isfinite(rv) & (rv > 0)
    for f in fs:
        ok &= np.isfinite(f) & (f > 0)
    return ok


def day_index(t_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(t_ms, np.int64) // C.DAY
    u, inv = np.unique(d, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    return u, inv, cnt


def nw_t(x: np.ndarray, lag: int = C.NW_LAG) -> float:
    from ai_trader.research.modelrisk.common import nw_var_mean

    x = np.asarray(x, float)
    if len(x) < 10:
        return float("nan")
    v = nw_var_mean(x, lag)
    return float(x.mean() / math.sqrt(v)) if v > 0 else float("nan")


def dm(t_ms, coin, d_row) -> dict:
    u, inv, cnt = day_index(t_ms)
    dd = np.bincount(inv, weights=d_row, minlength=len(u)) / cnt
    return {"t": nw_t(dd), "dbar": float(dd.mean()), "days": int(len(u)), "rows": int(len(d_row)), "coins": int(len(np.unique(coin))),
            "coins_per_day": float(cnt.mean())}


def signflip(t_ms, coin, d_row, B: int = 1000, seed: int = C.SEED) -> np.ndarray:
    from ai_trader.research.modelrisk.common import nw_var_mean

    u, inv, cnt = day_index(t_ms)
    uc, ci = np.unique(coin, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        s = rng.choice((-1.0, 1.0), len(uc))
        dd = np.bincount(inv, weights=d_row * s[ci], minlength=len(u)) / cnt
        v = nw_var_mean(dd, C.NW_LAG)
        out[b] = dd.mean() / math.sqrt(v) if v > 0 else 0.0
    return out


def compare(t_ms, coin, rv, f_base, f_chal, B: int = 1000, fixed_lines: tuple[float, float] | None = None, seed: int = C.SEED) -> dict:
    """DM of the challenger vs the base with the coin sign-flip lines (and, if given, the premise's equal-accuracy lines)."""
    ok = valid(rv, f_base, f_chal)
    if ok.sum() < 100:
        return {"rows": int(ok.sum()), "verdict": "data-failed"}
    qb, qc = ql(rv[ok], f_base[ok]), ql(rv[ok], f_chal[ok])
    d = qb - qc
    r = dm(t_ms[ok], coin[ok], d)
    nul = signflip(t_ms[ok], coin[ok], d, B, seed)
    hi_f, lo_f = float(np.quantile(nul, 0.95)), float(np.quantile(nul, 0.05))
    hi, lo = hi_f, lo_f
    if fixed_lines is not None:
        hi, lo = max(hi, fixed_lines[0]), min(lo, fixed_lines[1])
    r |= {"ql_base": float(qb.mean()), "ql_chal": float(qc.mean()), "rel": float(qc.mean() / qb.mean() - 1.0),
          "flip_hi": hi_f, "flip_lo": lo_f, "flip_mean": float(nul.mean()), "flip_sd": float(nul.std()), "hi": hi, "lo": lo,
          "fixed_lines": list(fixed_lines) if fixed_lines else None,
          "p_flip": float((np.sum(nul >= r["t"]) + 1) / (B + 1)),
          "verdict": "supports" if r["t"] > hi else ("contradicts" if r["t"] < lo else "inconclusive")}
    return r
