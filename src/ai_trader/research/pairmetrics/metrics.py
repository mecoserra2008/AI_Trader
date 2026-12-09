"""Tear-sheet formulas (pure, unit-tested in tests/test_pairmetrics.py).

Input convention: r = daily SIMPLE returns on account equity (fractions). Everything compounds in log space:
g = log(1 + r), equity E_t = E0 exp(sum g). Annualisation uses 365 days (perps trade every day).
"""
from __future__ import annotations

import math

import numpy as np

ANN = 365
RF = 0.037  # annual risk-free for the second Sharpe


def equity(r, e0: float = 1.0) -> np.ndarray:
    """E0 followed by the equity after each day."""
    g = np.log1p(np.asarray(r, float))
    return e0 * np.exp(np.r_[0.0, np.cumsum(g)])


def cagr(r) -> float:
    r = np.asarray(r, float)
    if len(r) == 0:
        return 0.0
    return float(math.exp(np.sum(np.log1p(r)) * ANN / len(r)) - 1.0)


def sharpe(r, rf: float = 0.0) -> float:
    r = np.asarray(r, float)
    if len(r) < 3 or np.std(r, ddof=1) == 0:
        return 0.0
    rfd = (1 + rf) ** (1 / ANN) - 1
    return float((np.mean(r) - rfd) / np.std(r, ddof=1) * math.sqrt(ANN))


def sortino(r, target: float = 0.0) -> float:
    """Mean excess over the target / downside deviation sqrt(mean(min(r - target, 0)^2)) over ALL days, x sqrt(365)."""
    r = np.asarray(r, float)
    if len(r) < 3:
        return 0.0
    dd = math.sqrt(np.mean(np.minimum(r - target, 0.0) ** 2))
    return float((np.mean(r) - target) / dd * math.sqrt(ANN)) if dd > 0 else float("inf") if np.mean(r) > target else 0.0


def drawdown(r, e0: float = 1.0) -> dict:
    """Max drawdown in % (of the running peak) and $, the longest under-water spell (days, recovered or not), and the
    days from the max-drawdown trough back to the old peak (None if not recovered)."""
    eq = equity(r, e0)
    pk = np.maximum.accumulate(eq)
    dd = 1.0 - eq / pk
    i = int(np.argmax(dd))
    mdd = float(dd[i])
    under = dd > 1e-12
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    ttr = None
    if mdd > 0:
        rec = np.flatnonzero(eq[i:] >= pk[i] * (1 - 1e-12))
        ttr = int(rec[0]) if len(rec) else None
    return {"maxdd": mdd, "maxdd_usd": float(np.max(pk - eq)), "dd_days_max": int(longest), "ttr_days": ttr,
            "ulcer": float(math.sqrt(np.mean((100 * dd) ** 2))), "dd_series": dd}


def calmar(r) -> float:
    m = drawdown(r)["maxdd"]
    c = cagr(r)
    return float(c / m) if m > 0 else float("inf") if c > 0 else 0.0


def var_cvar(r, q: float) -> tuple[float, float]:
    r = np.asarray(r, float)
    if not len(r):
        return 0.0, 0.0
    v = float(np.quantile(r, 1 - q))
    tail = r[r <= v]
    return -v, -float(np.mean(tail)) if len(tail) else -v


def _moments(r) -> tuple[float, float]:
    r = np.asarray(r, float)
    if len(r) < 4 or np.std(r) == 0:
        return 0.0, 0.0
    z = (r - r.mean()) / r.std()
    return float(np.mean(z**3)), float(np.mean(z**4) - 3.0)


def worst_period(r, groups: np.ndarray) -> float:
    """Worst compounded return over the given calendar groups (week / month ids)."""
    g = np.log1p(np.asarray(r, float))
    _, inv = np.unique(groups, return_inverse=True)
    return float(np.expm1(np.bincount(inv, g)).min()) if len(g) else 0.0


def light(r) -> dict:
    """Sharpe, CAGR, MaxDD, Calmar only (for CPCV paths and simulations)."""
    d = drawdown(r)["maxdd"]
    c = cagr(r)
    return {"sharpe": sharpe(r), "cagr": c, "maxdd": d, "calmar": c / d if d > 0 else float("nan")}


def tearsheet(r, e0: float = 1000.0, weeks=None, months=None, trades: dict | None = None) -> dict:
    """Full daily tear-sheet. `trades` (optional): net_usd (per trade), net_bp, hold_h, exposure, turnover, comps_usd."""
    r = np.asarray(r, float)
    n = len(r)
    g = np.log1p(r)
    dd = drawdown(r, e0)
    sk, ku = _moments(r)
    v95, c95 = var_cvar(r, 0.95)
    v99, c99 = var_cvar(r, 0.99)
    c = cagr(r)
    act = r[r != 0]
    out = {
        "days": n, "final_equity": float(e0 * math.exp(g.sum())) if n else e0, "cagr": c,
        "ann_ret_arith": float(np.mean(r) * ANN) if n else 0.0, "ann_ret_log": float(np.mean(g) * ANN) if n else 0.0,
        "ann_vol": float(np.std(r, ddof=1) * math.sqrt(ANN)) if n > 1 else 0.0,
        "sharpe": sharpe(r), "sharpe_rf": sharpe(r, RF), "sortino": sortino(r),
        "maxdd": dd["maxdd"], "maxdd_usd": dd["maxdd_usd"], "dd_days_max": dd["dd_days_max"], "ttr_days": dd["ttr_days"],
        "calmar": c / dd["maxdd"] if dd["maxdd"] > 0 else None, "mar": c / dd["maxdd"] if dd["maxdd"] > 0 else None,
        "ulcer": dd["ulcer"], "skew": sk, "exkurt": ku, "var95": v95, "cvar95": c95, "var99": v99, "cvar99": c99,
        "worst_day": float(r.min()) if n else 0.0,
        "worst_week": worst_period(r, weeks) if weeks is not None else None,
        "worst_month": worst_period(r, months) if months is not None else None,
        "hit_days_active": float(np.mean(act > 0)) if len(act) else None, "hit_days_all": float(np.mean(r > 0)) if n else None,
    }
    if trades is not None:
        nu = np.asarray(trades["net_usd"], float)
        nb = np.asarray(trades["net_bp"], float)
        w, lo = nu[nu > 0], nu[nu < 0]
        out.update({
            "n_trades": int(len(nu)), "trades_per_day": len(nu) / n if n else 0.0,
            "hit_trades": float(np.mean(nu > 0)) if len(nu) else None,
            "avg_win_usd": float(w.mean()) if len(w) else 0.0, "avg_loss_usd": float(lo.mean()) if len(lo) else 0.0,
            "profit_factor": float(w.sum() / -lo.sum()) if lo.sum() < 0 else None,
            "exp_trade_bp": float(nb.mean()) if len(nb) else 0.0, "exp_trade_usd": float(nu.mean()) if len(nu) else 0.0,
            "avg_hold_h": float(np.mean(trades["hold_h"])) if len(nu) else 0.0,
            "exposure": trades["exposure"], "turnover_x_per_year": trades["turnover"],
        })
        out.update({f"pnl_{k}_usd": float(v) for k, v in trades["comps_usd"].items()})
    return out
