"""VOLMON pure functions: size-multiplier paths for spec A trades, the daily R book with multipliers, and statistics.

Registered in research/hypotheses.yaml block VOLMON (8ccdc7b). No IO here; `crypto.py`, `book.py` and `futures.py` feed it.

Book convention (identical to modx.stage3b_use.daily_book when every multiplier is 1):
  den      = |entry - stop| + entry (c_in + c_out)                      (the at-risk sizing budget, 1 R)
  bar b    = side (p_b - p_{b-1}) / den x m_held                          (marked at 4h closes; the exit bar at the exit)
  entry    = - c_in entry m_entry / den   on the entry close's book day
  exit     = - c_out exit m_held / den    on the exit's book day (closed trades only)
  resize   = - |dm| p_j c_rs / den        at decision close j; turnover |dm| p_j / den (resized notional per 1 R)
The multiplier is decided at a close with information at that close and applies to the next interval.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

DAY = 86_400_000


@dataclass(frozen=True)
class Rule:
    """kind: 'fixed' (A0), 'const_risk' (U1 / U3: m = clip(sigma_ref / sigma_t, lo, hi)), 'spike' (U4: m = min(1, theta / rho_t)).
    every_close: decide at every 4h close (else only at 00:00 UTC closes). buf: resize only if |m* / m - 1| > buf."""

    kind: str = "fixed"
    lo: float = 0.5
    hi: float = 2.0
    buf: float = 0.20
    theta: float = 1.5
    every_close: bool = False


def _decide(rule: Rule, sig: np.ndarray, rho: np.ndarray | None, j: int, sref: float) -> float:
    if rule.kind == "const_risk":
        s = sig[j]
        if not (np.isfinite(s) and s > 0 and np.isfinite(sref) and sref > 0):
            return float("nan")
        return float(min(max(sref / s, rule.lo), rule.hi))
    if rule.kind == "spike":
        r = rho[j] if rho is not None else float("nan")
        if not (np.isfinite(r) and r > 0):
            return float("nan")
        return float(min(1.0, rule.theta / r))
    return 1.0


def trade_book(trades: list[dict], open_tr: dict | None, cms: np.ndarray, cl: np.ndarray, c_in: float, c_out: float, c_rs: float,
               rule: Rule, sig: np.ndarray | None = None, rho: np.ndarray | None = None) -> dict[str, dict[int, float]]:
    """Daily dicts {book_day: value} for 'pnl' (net R incl. resize costs), 'rs_cost' (R), 'turn' (resized notional per R)
    and 'gross_exp' (sum over bars of m_held / den x p, a notional-exposure diagnostic) for one symbol."""
    bday = ((cms - 1) // DAY).astype(np.int64)
    daily = {"pnl": {}, "rs_cost": {}, "turn": {}, "mexp": {}}

    def add(key: str, d: int, v: float) -> None:
        daily[key][d] = daily[key].get(d, 0.0) + v

    n = len(cms)
    items = [(t, True) for t in trades] + ([(dict(open_tr, exit_ms=int(cms[-1]), exit=float(cl[-1])), False)] if open_tr else [])
    is_midnight = (cms % DAY) == 0
    for tr, closed in items:
        den = abs(tr["entry"] - tr["stop"]) + tr["entry"] * (c_in + c_out)
        side, e, x = tr["side"], tr["entry"], tr["exit"]
        i0 = int(np.searchsorted(cms, tr["entry_ms"]))
        i1 = int(np.searchsorted(cms, tr["exit_ms"], side="left"))
        # entry multiplier and the risk reference
        sref = float("nan")
        if rule.kind == "const_risk":
            for j in range(i0, min(i1, n)):
                if np.isfinite(sig[j]) and sig[j] > 0:
                    sref = float(sig[j])
                    break
            m = 1.0
        elif rule.kind == "spike":
            g = _decide(rule, sig, rho, i0, sref) if i0 < n else float("nan")
            m = g if np.isfinite(g) else 1.0
        else:
            m = 1.0
        add("pnl", int(bday[i0]), -c_in * e * m / den)
        prev = e
        last = min(i1, n - 1)
        for b in range(i0 + 1, last + 1):
            j = b - 1                                     # decision at close j (j > i0: the entry close fixed m_entry)
            if j > i0 and rule.kind != "fixed" and (rule.every_close or is_midnight[j]):
                mt = _decide(rule, sig, rho, j, sref)
                if np.isfinite(mt) and abs(mt / m - 1.0) > rule.buf:
                    t_ = abs(mt - m) * cl[j] / den
                    add("turn", int(bday[j]), t_)
                    add("rs_cost", int(bday[j]), t_ * c_rs)
                    add("pnl", int(bday[j]), -t_ * c_rs)
                    m = mt
            px = x if (b == i1 and closed) else cl[b]
            add("pnl", int(bday[b]), side * (px - prev) / den * m)
            add("mexp", int(bday[b]), m)
            prev = px
        if closed:
            add("pnl", int((tr["exit_ms"] - 1) // DAY), -c_out * x * m / den)
    return daily


def spike_ratio(origin_ms: np.ndarray, sigma: np.ndarray, days: int = 30, min_days: int = 20) -> np.ndarray:
    """rho_t = sigma_t / mean(sigma over the hourly origins in [t - days, t)), NaN when fewer than min_days x 24 finite
    origins in the window. origin_ms must be sorted (hourly)."""
    o = np.asarray(origin_ms, np.int64)
    s = np.asarray(sigma, float)
    ok = np.isfinite(s)
    cs = np.r_[0.0, np.cumsum(np.where(ok, s, 0.0))]
    cn = np.r_[0, np.cumsum(ok.astype(np.int64))]
    lo = np.searchsorted(o, o - days * DAY, side="left")
    hi = np.arange(len(o))                                  # window excludes t itself
    cnt = cn[hi] - cn[lo]
    mean = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan)
    rho = s / mean
    rho[cnt < min_days * 24] = np.nan
    return rho


# ---------------------------------------------------------------------------------------------------------------- stats
def sharpe(x: np.ndarray, ppy: float = 365.0) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


def max_dd_sum(x: np.ndarray) -> float:
    """Max drawdown of cumulative SUMS (R units), positive."""
    c = np.cumsum(np.asarray(x, float))
    return float(np.max(np.maximum.accumulate(np.r_[0.0, c])[1:] - c)) if len(c) else 0.0


def max_dd_comp(x: np.ndarray) -> float:
    """Max drawdown of compounded simple returns, positive fraction."""
    eq = np.cumprod(1 + np.asarray(x, float))
    return float(-(eq / np.maximum.accumulate(eq) - 1).min()) if len(eq) else 0.0


def es(x: np.ndarray, q: float = 0.05) -> float:
    """Expected shortfall as a positive loss: - mean of the worst q share of days."""
    x = np.sort(np.asarray(x, float))
    k = max(1, int(math.floor(q * len(x))))
    return float(-x[:k].mean())


def es_ratio(x: np.ndarray, q: float = 0.05) -> float:
    sd = np.asarray(x, float).std(ddof=1)
    return es(x, q) / sd if sd > 0 else float("nan")


def worst_week(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(np.min(np.convolve(x, np.ones(7), "valid"))) if len(x) >= 7 else float("nan")


def nw_t(x: np.ndarray, lag: int = 10) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 20:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def sb_indices(n: int, reps: int, block: float, seed: int) -> np.ndarray:
    """(reps, n) int32 stationary-bootstrap index matrix (Politis-Romano, mean block `block`), built row by row."""
    rng = np.random.default_rng(seed)
    idx = np.empty((reps, n), dtype=np.int32)
    p = 1.0 / block
    for r in range(reps):
        st = rng.integers(0, n, size=n)
        nw = rng.random(n) < p
        nw[0] = True
        # position within the current block: cumulative count since the last block start
        grp = np.cumsum(nw) - 1
        starts = np.flatnonzero(nw)
        off = np.arange(n) - starts[grp]
        idx[r] = (st[starts][grp] + off) % n
    return idx


def paired(a: np.ndarray, b: np.ndarray, stat: Callable[[np.ndarray], float], idx: np.ndarray) -> dict:
    """stat(a) - stat(b) with one-sided bootstrap p-values: p_le0 = share of resampled differences <= 0 (evidence for > 0)."""
    obs = stat(a) - stat(b)
    ds = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    return {"diff": float(obs), "p_le0": float(np.mean(ds <= 0)), "p_ge0": float(np.mean(ds >= 0)),
            "ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))], "se": float(ds.std(ddof=1))}


def summary(x: np.ndarray, ppy: float = 365.0, units: str = "R") -> dict:
    x = np.asarray(x, float)
    if len(x) < 20:
        return {"days": int(len(x))}
    return {"days": int(len(x)), "sharpe": sharpe(x, ppy), "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "total": float(x.sum()),
            "max_dd": max_dd_sum(x) if units == "R" else max_dd_comp(x), "es5": es(x), "es5_sd": es_ratio(x), "worst_day": float(x.min()),
            "worst_week": worst_week(x), "nw_t": nw_t(x)}


def rolling_vol_cv(x: np.ndarray, win: int = 30) -> float:
    """Coefficient of variation of the rolling `win`-day standard deviation."""
    x = np.asarray(x, float)
    if len(x) < 2 * win:
        return float("nan")
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    m = (c1[win:] - c1[:-win]) / win
    v = np.maximum((c2[win:] - c2[:-win]) / win - m * m, 0.0)
    s = np.sqrt(v)
    return float(s.std() / s.mean()) if s.mean() > 0 else float("nan")


def verdict_3a(is_: dict, ho: dict, alpha: float = 0.15) -> dict:
    """Section-3a rule used by every VOLMON Sharpe hypothesis: supports iff IS p_le0 < alpha and HO diff > 0; contradicts
    iff IS diff < 0 with p_ge0 < alpha and HO diff < 0. Per-segment rows: IS by its own test, HO by its sign (and p)."""
    sup = is_["diff"] > 0 and is_["p_le0"] < alpha and ho["diff"] > 0
    con = is_["diff"] < 0 and is_["p_ge0"] < alpha and ho["diff"] < 0
    v = "supports" if sup else ("contradicts" if con else "inconclusive")
    seg_is = "supports" if (is_["diff"] > 0 and is_["p_le0"] < alpha) else ("contradicts" if (is_["diff"] < 0 and is_["p_ge0"] < alpha) else "inconclusive")
    seg_ho = "supports" if (ho["diff"] > 0 and ho["p_le0"] < alpha) else ("contradicts" if (ho["diff"] < 0 and ho["p_ge0"] < alpha) else "inconclusive")
    return {"verdict": v, "llm_in_sample": seg_is, "clean_holdout": seg_ho}
