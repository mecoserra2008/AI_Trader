"""STOPBN core: the era replay of GATEAUD's cap stepper, the entry-day bootstrap and the verdict rule.

era_replay   killmon.stopcap.replay_variant's loop (gateaud.cap.Stepper; each Monday 00:00 UTC the pinned H-STOP1 prior /
             update / bounds on the replay's own winners selected by killmon.stopcap.select, MAE floored at `floor`, the cap in
             force sets each entry's stop multiple through trend_sleeves.stop_k), restarted flat from the 4.0 prior at the
             era start, plus the winner list used at the era's last Monday (the era-end cap). The loop is the same code
             path; run.py checks the cap path equals killmon.stopcap.replay_variant's exactly.
boot_days    winners at the last Monday resampled by UTC entry day (iid days with replacement, B draws); per draw the cap
             = killmon.stopcap.cap_from(resampled MAE, floor); lb90 / ub90 = the 5 % / 95 % quantiles. The cap's feedback
             on later stops is not re-simulated inside the bootstrap (disclosed, as GATEAUD).
verdict      era passes iff lb90 > 4.0; contradicts iff ub90 < 4.0.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import polars as pl
from scipy import stats

from . import common as C


def era_replay(st: dict, lo: int, hi: int, how: str = "exit", floor: float = C.FLOOR) -> dict:
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.gateaud import common as G
    from ai_trader.research.killmon import stopcap as KS
    from ai_trader.risk import stop_posterior as SP

    steps = {s: GC.Stepper(s, st["data"][s], lo) for s in st["symbols"]}
    mons = G.mondays(lo, hi + 1)
    bounds = list(mons) + [hi]
    path, final = [], None
    cap = SP.PRIOR_CAP_SIGMA
    for b in bounds:
        k_now = stop_k(cap)
        for sp in steps.values():
            sp.advance(b, lambda _t, kk=k_now: kk)
        if b == hi and b not in mons:
            break
        closed = [t for sp in steps.values() for t in sp.trades if t["exit_ms"] < b]
        open_e = [int(sp.ets) for sp in steps.values() if sp.pos != 0]
        win = KS.select(closed, open_e, b, how)
        cap, q = KS.cap_from([t["mae_sigma"] for t in win], floor)
        path.append({"monday_ms": int(b), "n_winners": len(win), "n_closed": len(closed), "n_open": len(open_e), "cap": cap, "q90_predictive": q})
        final = {"monday_ms": int(b), "winners": [{"symbol": t["symbol"], "entry_ms": int(t["entry_ms"]), "exit_ms": int(t["exit_ms"]),
                                                   "mae_sigma": float(t["mae_sigma"]), "stop_k": float(t["stop_k"])} for t in win]}
    trades = [t for sp in steps.values() for t in sp.trades]
    return {"trades": pl.DataFrame(trades) if trades else pl.DataFrame(), "path": path, "final": final}


# ------------------------------------------------------------------------------------------- the pinned cap, vectorised
def cap_fast(x_log: np.ndarray) -> float:
    """stop_posterior: prior() -> update(x) -> quantile(0.9) clipped to bounds(); identical arithmetic, no object churn."""
    from ai_trader.risk import stop_posterior as SP

    p = _PRIOR or _set_prior()
    lo, hi = _BOUNDS
    x = x_log[np.isfinite(x_log)]
    n = len(x)
    if n == 0:
        q = math.exp(p.m + float(stats.t.ppf(SP.PRIOR_QUANTILE, p.df)) * p.scale)
        return min(max(q, lo), hi)
    xbar = float(x.mean())
    ss = float(((x - xbar) ** 2).sum())
    kn = p.kappa + n
    mn = (p.kappa * p.m + n * xbar) / kn
    an = p.a + n / 2.0
    bn = p.b + 0.5 * ss + p.kappa * n * (xbar - p.m) ** 2 / (2.0 * kn)
    scale = math.sqrt(bn * (kn + 1.0) / (an * kn))
    q = math.exp(mn + _tq(2.0 * an) * scale)
    return min(max(q, lo), hi)


@functools.lru_cache(maxsize=100_000)
def _tq(df: float) -> float:
    return float(stats.t.ppf(0.9, df))


_PRIOR = None
_BOUNDS = (2.5, 6.0)


def _set_prior():
    global _PRIOR, _BOUNDS
    from ai_trader.risk import stop_posterior as SP

    _PRIOR = SP.prior()
    _BOUNDS = SP.bounds()
    return _PRIOR


def caps_batch(X: np.ndarray) -> np.ndarray:
    """cap_fast over the rows of X (B x n, log MAE, all finite)."""
    p = _PRIOR or _set_prior()
    lo, hi = _BOUNDS
    n = X.shape[1]
    xbar = X.mean(1)
    ss = ((X - xbar[:, None]) ** 2).sum(1)
    kn = p.kappa + n
    mn = (p.kappa * p.m + n * xbar) / kn
    an = p.a + n / 2.0
    bn = p.b + 0.5 * ss + p.kappa * n * (xbar - p.m) ** 2 / (2.0 * kn)
    scale = np.sqrt(bn * (kn + 1.0) / (an * kn))
    q = np.exp(mn + float(stats.t.ppf(0.9, 2.0 * an)) * scale)
    return np.clip(q, lo, hi)


def boot_days(mae: np.ndarray, entry_ms: np.ndarray, floor: float, *, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """Entry-day bootstrap of the era-end cap. Returns cap (point), q05 / q50 / q95, P(cap* > 4), n winners, n days."""
    mae, entry_ms = np.asarray(mae, float), np.asarray(entry_ms, np.int64)
    ok = np.isfinite(mae)
    mae, entry_ms = mae[ok], entry_ms[ok]
    x = np.log(np.maximum(mae, floor))
    point = cap_fast(x)
    if len(x) == 0:
        return {"cap": point, "n": 0, "days": 0, "q05": None, "q50": None, "q95": None, "p_gt4": None}
    day = entry_ms // C.DAY
    ud, inv = np.unique(day, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(ud))]
    rng = np.random.default_rng(seed)
    caps = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(ud), len(ud))
        ii = np.concatenate([groups[k] for k in pick])
        caps[b] = cap_fast(x[ii])
    return {"cap": point, "n": int(len(x)), "days": int(len(ud)), "q05": float(np.quantile(caps, 0.05)), "q50": float(np.quantile(caps, 0.5)),
            "q95": float(np.quantile(caps, 0.95)), "p_gt4": float((caps > C.PRIOR_CAP).mean()), "n_boot": n_boot, "seed": seed}


def era_verdict(b: dict) -> dict:
    lb, ub = b.get("q05"), b.get("q95")
    return {"pass": bool(lb is not None and lb > C.PRIOR_CAP), "contra": bool(ub is not None and ub < C.PRIOR_CAP)}


def segment_verdicts(cells: dict) -> dict:
    """IS: supports iff every IS era passes; contradicts iff some IS era contradicts. HO: supports iff IS supports and HO
    passes; contradicts iff HO contradicts."""
    v = {e: era_verdict(cells[e]) for e in C.SEGS if e in cells}
    if any(v[e]["contra"] for e in C.IS_ERAS):
        is_v = "contradicts"
    elif all(v[e]["pass"] for e in C.IS_ERAS):
        is_v = "supports"
    else:
        is_v = "inconclusive"
    if v["HO"]["contra"]:
        ho_v = "contradicts"
    elif is_v == "supports" and v["HO"]["pass"]:
        ho_v = "supports"
    else:
        ho_v = "inconclusive"
    return {"eras": v, "llm_in_sample": is_v, "clean_holdout": ho_v}
