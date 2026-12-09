"""PAIRSTRESS pure pieces (unit-tested in tests/test_pairstress.py): past-only book weights, HAC condition tests,
stationary-bootstrap Monte Carlo, scenario losses, the daily $ stop and budget sizing.

Units: sleeve daily returns are SIMPLE returns on account equity; trade P&L is bp of the leg-A notional N_A.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_trader.research.pairmetrics import metrics as M


# ------------------------------------------------------------------------------------------------ book weights
def weights(R: pd.DataFrame, scheme: str, win: int = 30, minp: int = 10) -> pd.DataFrame:
    """Daily weights over the sleeves live that day (NaN = not live), from data up to t-1 only.

    ivol30: inverse 30-day vol (min 10 d), shifted one day. For two sleeves this IS equal risk contribution (ERC):
            w_i ∝ 1/σ_i solves the 2-asset ERC whatever the correlation.
    ivolx : inverse expanding vol (min 10 d), shifted one day.
    fixed : 50/50 when both are live, 100 % on the one that is live otherwise."""
    live = R.notna()
    if scheme == "fixed":
        w = live.astype(float)
    else:
        vol = (R.rolling(win, min_periods=minp).std() if scheme == "ivol30" else R.expanding(min_periods=minp).std()).shift(1)
        inv = (1 / vol.where(vol > 0)).where(live)
        none = inv.notna().sum(axis=1).eq(0)  # nobody has a past vol yet: equal weight over the live sleeves
        w = inv.fillna(0.0)
        w.loc[none] = live.loc[none].astype(float)
    s = w.sum(axis=1)
    return w.div(s.where(s > 0), axis=0).fillna(0.0)


def combine(R: pd.DataFrame, scheme: str) -> tuple[pd.Series, pd.DataFrame]:
    w = weights(R, scheme)
    return (w * R.fillna(0.0)).sum(axis=1), w


# ------------------------------------------------------------------------------------------------ condition tests
def hac_diff(y: np.ndarray, d: np.ndarray, lags: int) -> dict:
    """OLS y = a + b·D with Newey-West SEs: b = mean(y | D) − mean(y | not D). Needs >= 3 obs on each side."""
    import statsmodels.api as sm

    y, d = np.asarray(y, float), np.asarray(d, float)
    ok = np.isfinite(y) & np.isfinite(d)
    y, d = y[ok], d[ok]
    n1 = int(d.sum())
    if n1 < 3 or len(d) - n1 < 3:
        return {"n_in": n1, "n_out": int(len(d) - n1), "mean_in": float(y[d > 0].mean()) if n1 else None,
                "mean_out": float(y[d == 0].mean()) if len(d) - n1 else None, "diff": None, "t": None, "p": None}
    r = sm.OLS(y, sm.add_constant(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"n_in": n1, "n_out": int(len(d) - n1), "mean_in": float(y[d > 0].mean()), "mean_out": float(y[d == 0].mean()),
            "diff": float(r.params[1]), "t": float(r.tvalues[1]), "p": float(r.pvalues[1]),
            "share_loss_in": float(-y[(d > 0) & (y < 0)].sum() / max(-y[y < 0].sum(), 1e-12))}


def bh(p: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg q-values (None stays None)."""
    idx = [i for i, v in enumerate(p) if v is not None and np.isfinite(v)]
    q = [None] * len(p)
    if not idx:
        return q
    pv = np.array([p[i] for i in idx])
    o = np.argsort(pv)
    m = len(pv)
    adj = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    for k, j in enumerate(o):
        q[idx[j]] = float(min(adj[k], 1.0))
    return q


def terciles(x: pd.Series) -> pd.Series:
    """0/1/2 by the sample terciles (NaN stays NaN)."""
    q1, q2 = x.quantile([1 / 3, 2 / 3])
    return pd.Series(np.where(x.isna(), np.nan, np.where(x <= q1, 0, np.where(x <= q2, 1, 2))), index=x.index)


# ------------------------------------------------------------------------------------------------ Monte Carlo
def stationary_paths(n_src: int, n_out: int, block: float, n_paths: int, rng: np.random.Generator) -> np.ndarray:
    from ai_trader.sim.resample import stationary_indices

    return stationary_indices(n_src, n_out, block, n_paths, rng)


def mc_summary(r: np.ndarray, n_paths: int = 5000, horizon: int = 365, block: float = 5.0, seed: int = 0) -> dict:
    """Stationary block bootstrap of daily simple returns r (1-D, or 2-D sims x days: each path draws one sim row).
    Returns the distribution of MaxDD, longest under-water spell, annual return; P(loss year), P(DD > 10 %), ES."""
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(np.asarray(r, float))
    rows = rng.integers(0, X.shape[0], n_paths)
    ix = stationary_paths(X.shape[1], horizon, block, n_paths, rng)
    P = X[rows[:, None], ix]
    g = np.log1p(P)
    eq = np.exp(np.cumsum(g, axis=1))
    eq = np.c_[np.ones(n_paths), eq]
    pk = np.maximum.accumulate(eq, axis=1)
    dd = 1 - eq / pk
    mdd = dd.max(axis=1)
    under = dd > 1e-12
    # longest under-water run per path
    run = np.zeros(n_paths)
    best = np.zeros(n_paths)
    for t in range(under.shape[1]):
        run = np.where(under[:, t], run + 1, 0)
        best = np.maximum(best, run)
    ann = eq[:, -1] - 1
    q5 = np.quantile(ann, 0.05)
    pct = lambda a: {k: float(np.quantile(a, v)) for k, v in (("p5", .05), ("p50", .5), ("p95", .95), ("p99", .99))}  # noqa: E731
    return {"n_paths": n_paths, "horizon_days": horizon, "mean_block_days": block, "maxdd": pct(mdd), "underwater_days": pct(best),
            "ann_return": pct(ann), "p_loss_year": float(np.mean(ann < 0)), "p_dd_gt_10pct": float(np.mean(mdd > 0.10)),
            "p_dd_gt_5pct": float(np.mean(mdd > 0.05)), "es5_ann_return": float(ann[ann <= q5].mean()),
            "es1_daily": float(-np.mean(np.sort(P.ravel())[: max(1, P.size // 100)]))}


# ------------------------------------------------------------------------------------------------ scenarios
def notional_a(e: float, L: float, w: float = 1.0, hbar: float = 1.0) -> float:
    """Leg-A notional of a sleeve with book weight w at gross leverage L: N_A = w L E / (1 + |h|)."""
    return w * L * e / (1.0 + hbar)


def gap_loss(n_a: float, gap: float, hedge_follow: float = 0.0) -> float:
    """$ loss of an open pair position when one leg gaps adversely by `gap` (fraction) and the other leg follows only
    `hedge_follow` of it (0 = hedge break, 1 = fully hedged). Loss is always >= 0."""
    return abs(n_a * gap * (1.0 - hedge_follow))


def funding_loss(n_a: float, rate_8h: float, settlements: int = 1) -> float:
    return abs(n_a * rate_8h) * settlements


def depeg_loss(n_b: float, usdc: float, margin_usdc: float = 0.0) -> dict:
    """USDC-margined leg B (quoted in USDC) against a USDT leg A on the same asset. If USDC trades at `usdc` USDT the
    USDC price of the asset is P/usdc, so the log spread moves by log(usdc). Worst side (short the USDC leg): pays
    n_b (1/usdc − 1) in USDC; plus the USD value lost on USDC collateral."""
    pnl_leg = n_b * (1.0 / usdc - 1.0)
    coll = margin_usdc * (1.0 - usdc)
    return {"leg": abs(pnl_leg), "collateral": abs(coll), "total": abs(pnl_leg) + abs(coll)}


def size_for_budget(loss_per_usd_na: float, budget: float) -> float:
    """Largest N_A whose modelled loss stays within the $ budget (loss_per_usd_na = loss per $1 of N_A)."""
    return float("inf") if loss_per_usd_na <= 0 else budget / loss_per_usd_na


# ------------------------------------------------------------------------------------------------ daily stop
def daily_stop(bar_pnl: np.ndarray, day: np.ndarray, stop: float, exit_cost: np.ndarray | None = None) -> dict:
    """bar_pnl: $ P&L per bar (realised + mark-to-market), day: UTC day id per bar. When the day's cumulative P&L first
    reaches −stop, pay `exit_cost` at that bar (flattening) and drop the rest of that day's P&L.
    Returns the daily P&L with and without the rule and the trigger days."""
    bar_pnl = np.asarray(bar_pnl, float)
    ud, inv = np.unique(day, return_inverse=True)
    raw = np.bincount(inv, bar_pnl, minlength=len(ud))
    out = raw.copy()
    trig = []
    starts = np.r_[0, np.flatnonzero(np.diff(inv)) + 1]
    ends = np.r_[starts[1:], len(inv)]
    for k, (a, b) in enumerate(zip(starts, ends)):
        c = np.cumsum(bar_pnl[a:b])
        hit = np.flatnonzero(c <= -stop)
        if len(hit):
            j = int(hit[0])
            out[inv[a]] = c[j] - (exit_cost[a + j] if exit_cost is not None else 0.0)
            trig.append(int(ud[inv[a]]))
    return {"raw": raw, "stopped": out, "trigger_days": trig}


def sheet(r: np.ndarray, idx: pd.DatetimeIndex, e0: float = 1000.0) -> dict:
    iso = idx.isocalendar()
    return M.tearsheet(np.asarray(r, float), e0, (iso.year * 100 + iso.week).to_numpy(), (idx.year * 12 + idx.month).to_numpy())


def med_sheets(X: np.ndarray, idx: pd.DatetimeIndex, e0: float = 1000.0) -> dict:
    rows = [sheet(x, idx, e0) for x in np.atleast_2d(X)]
    out = {}
    for k in rows[0]:
        v = np.array([np.nan if r[k] is None else r[k] for r in rows], float)
        out[k] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
    if len(rows) > 1:
        sr = np.array([r["sharpe"] for r in rows])
        out["sharpe_p5"], out["sharpe_p95"] = float(np.percentile(sr, 5)), float(np.percentile(sr, 95))
    return out


def ann_sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else 0.0
