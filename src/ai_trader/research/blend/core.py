"""BLEND pure pieces (unit-tested in tests/test_blend.py): metrics on daily log returns, the TradFi trading-day clock,
past-only weight schemes (EW / IV / ERC / Ledoit-Wolf min-variance), the monthly-rebalance drift backtest with turnover
costs, overlays, and the paired block-bootstrap Sharpe test.

Conventions: g = daily LOG return on equity, r = exp(g) - 1 the simple return. Annualisation 365 calendar days for every
series (TradFi series carry 0 on non-trading days, so their calendar-day variance sums to the right annual variance).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ANN = 365


# ============================================================================================ metrics
def drawdown(g: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Under-water series (fraction below the running peak), max drawdown, longest under-water spell in days."""
    lg = np.r_[0.0, np.cumsum(g)]
    dd = 1.0 - np.exp(lg - np.maximum.accumulate(lg))
    longest = run = 0
    for u in dd > 1e-12:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return dd[1:], float(dd.max()), int(longest)


def metrics(g: pd.Series, rf: pd.Series | None = None, min_days: int = 120) -> dict:
    """Tear-sheet of a daily log-return series (NaNs dropped). rf: daily log T-bill return on the same index."""
    g = g.dropna()
    n = len(g)
    if n < 2:
        return {"n": n}
    x = g.to_numpy(float)
    rfx = rf.reindex(g.index).ffill().fillna(0.0).to_numpy(float) if rf is not None else np.zeros(n)
    ex = x - rfx
    sd = float(np.std(x, ddof=1))
    _, mdd, dur = drawdown(x)
    cagr = math.exp(x.sum() * ANN / n) - 1
    down = math.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    act = x != 0
    from scipy.stats import kurtosis, skew

    return {
        "start": str(g.index[0].date()), "end": str(g.index[-1].date()), "n": n, "short": n < min_days,
        "cagr": cagr, "vol": sd * math.sqrt(ANN),
        "sharpe": float(ex.mean() / sd * math.sqrt(ANN)) if sd > 0 else None,
        "sharpe0": float(x.mean() / sd * math.sqrt(ANN)) if sd > 0 else None,
        "sortino": float(ex.mean() / down * math.sqrt(ANN)) if down > 0 else None,
        "maxdd": mdd, "calmar": cagr / mdd if mdd > 0 else None, "dd_days": dur,
        "skew": float(skew(x)), "kurt": float(kurtosis(x)),  # excess kurtosis
        "worst": float(math.expm1(x.min())), "hit": float((x[act] > 0).mean()) if act.any() else None,
        "in_mkt": float(act.mean()),
    }


# ============================================================================================ clocks
def to_trading_clock(g: pd.DataFrame, tdays: pd.DatetimeIndex) -> pd.DataFrame:
    """Sum daily log returns of each column onto the next TradFi trading day (weekend / holiday returns land on the next
    session), so 24/7 series and TradFi closes are compared on the same clock. NaN only where every summed day is NaN."""
    td = pd.DatetimeIndex(sorted(tdays))
    pos = td.searchsorted(g.index)  # first trading day >= date
    ok = pos < len(td)
    key = pd.Series(td[np.minimum(pos, len(td) - 1)], index=g.index)
    gg = g[ok]
    return gg.groupby(key[ok]).sum(min_count=1)


# ============================================================================================ covariance / weights
def lw_cov(X: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards a scaled identity."""
    from sklearn.covariance import LedoitWolf

    return LedoitWolf().fit(X - X.mean(0)).covariance_


def w_ew(S: np.ndarray) -> np.ndarray:
    return np.full(S.shape[0], 1.0 / S.shape[0])


def w_iv(S: np.ndarray) -> np.ndarray:
    iv = 1.0 / np.sqrt(np.maximum(np.diag(S), 1e-18))
    return iv / iv.sum()


def w_erc(S: np.ndarray, iters: int = 5000, tol: float = 1e-12) -> np.ndarray:
    """Long-only equal risk contribution, sum 1: cyclical coordinate descent on the Spinu (2013) convex program
    min 0.5 w'Sw - sum(b_i log w_i), b_i = 1/n (Griveau-Billion, Richard, Roncalli 2013). Every w_i stays > 0 even with
    negative correlations (a naive fixed point w ∝ sqrt(w / Sw) breaks there)."""
    n = S.shape[0]
    sc = float(np.mean(np.diag(S)))
    A = S / sc
    b = np.full(n, 1.0 / n)
    w = w_iv(A)
    for _ in range(iters):
        w_old = w.copy()
        for i in range(n):
            c = float(A[i] @ w - A[i, i] * w[i])
            w[i] = (-c + math.sqrt(c * c + 4 * A[i, i] * b[i])) / (2 * A[i, i])
        if np.abs(w - w_old).max() < tol:
            break
    return w / w.sum()


def w_mv(S: np.ndarray) -> np.ndarray:
    """Long-only minimum variance, sum 1 (SLSQP from inverse-variance start)."""
    from scipy.optimize import minimize

    n = S.shape[0]
    sc = float(np.mean(np.diag(S)))
    A = S / sc
    x0 = 1 / np.maximum(np.diag(A), 1e-12)
    x0 /= x0.sum()
    res = minimize(lambda w: w @ A @ w, x0, jac=lambda w: 2 * A @ w, method="SLSQP", bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], options={"maxiter": 500, "ftol": 1e-14})
    w = np.clip(res.x if res.success else x0, 0, None)
    return w / w.sum()


SCHEMES = {"EW": w_ew, "IV": w_iv, "ERC": w_erc, "MV": w_mv}


# ============================================================================================ backtest
def month_starts(idx: pd.DatetimeIndex) -> set:
    s = {idx[0]}
    s |= {d for d in idx if d.day == 1}
    return s


def backtest(R: pd.DataFrame, rf: pd.Series, scheme: str | None, cost: dict, *, fixed: dict | None = None, window: int = 90,
             minp: int = 30, vt: float | None = None, gross_cap: float = 2.0, overlay: dict | None = None,
             ovl_vol: float = 0.05, ovl_cap: float = 3.0, ovl_cost: float = 5.5, start=None) -> dict:
    """Monthly-rebalanced drift backtest on daily SIMPLE returns R (NaN = sleeve not live / no data that day).

    Weights for rebalance day t use R up to t-1 only (rolling `window`, >= `minp` obs). A sleeve is eligible at t if it has
    >= minp past non-NaN days and is live on t-1. scheme in SCHEMES or None with `fixed` = {col: weight} (renormalised over
    the eligible cols). vt: scale the core weights to that predicted annual vol (gross <= gross_cap, remainder in cash at rf,
    negative = borrowing at rf). overlay: {col: True}, unfunded sleeves scaled to ovl_vol predicted vol (<= ovl_cap), held as
    a constant fraction of equity, re-set monthly. cost: bp per side per column (turnover |w_new - w_drift|).
    Returns daily simple and log returns, monthly target weights, turnover and cost totals."""
    overlay = overlay or {}
    core = [c for c in R.columns if c not in overlay]
    rfs = np.expm1(rf.reindex(R.index).ffill().fillna(0.0))
    idx = R.index if start is None else R.index[R.index >= pd.Timestamp(start)]
    rebal = month_starts(idx)
    Rv = R.to_numpy(float)
    cpos = {c: i for i, c in enumerate(R.columns)}
    w = pd.Series(0.0, index=core)
    so = pd.Series(0.0, index=list(overlay))
    out_r, W, tot_to, tot_cost = [], {}, 0.0, 0.0
    i0 = R.index.get_loc(idx[0])
    for k, t in enumerate(idx):
        i = i0 + k
        if t in rebal:
            past = R.iloc[max(0, i - window):i]
            cnt = R.iloc[:i].notna().sum()
            live_prev = R.iloc[i - 1].notna() if i > 0 else pd.Series(False, index=R.columns)
            elig = [c for c in core if cnt[c] >= minp and live_prev[c]]
            tgt = pd.Series(0.0, index=core)
            if elig:
                P = past[elig].dropna()  # days on which every eligible sleeve was live (>= minp by eligibility)
                if len(P) < minp:
                    P = past[elig].fillna(0.0)
                S = lw_cov(P.to_numpy()) if len(P) >= minp else np.diag(P.var().to_numpy())
                if scheme is not None:
                    ww = SCHEMES[scheme](S)
                else:
                    fw = np.array([fixed.get(c, 0.0) for c in elig])
                    ww = fw / fw.sum() if fw.sum() > 0 else np.zeros(len(elig))
                if vt is not None:
                    pv = math.sqrt(max(ww @ S @ ww, 1e-18) * ANN)
                    ww = ww * min(vt / pv, gross_cap)
                tgt[elig] = ww
            ntgt = pd.Series(0.0, index=list(overlay))
            for c in overlay:
                p = R[c].iloc[max(0, i - window):i].dropna()
                if cnt[c] >= minp and live_prev[c] and p.std() > 0:
                    ntgt[c] = min(ovl_vol / (p.std() * math.sqrt(ANN)), ovl_cap)
            to = (tgt - w).abs()
            c_bp = float(sum(to[c] * cost.get(c, 5.5) for c in core)) + float(((ntgt - so).abs() * ovl_cost).sum())
            tot_to += float(to.sum()) + float((ntgt - so).abs().sum())
            w, so = tgt, ntgt
            W[str(t.date())] = {**{c: float(v) for c, v in w.items() if v != 0}, **{f"ovl:{c}": float(v) for c, v in so.items() if v != 0}}
        else:
            c_bp = 0.0
        x = np.array([Rv[i, cpos[c]] for c in core])
        x = np.where(np.isfinite(x), x, 0.0)
        cash = 1.0 - float(w.sum())
        rp_core = float(w.to_numpy() @ x) + cash * float(rfs.iloc[i])
        ro = sum(so[c] * (Rv[i, cpos[c]] if np.isfinite(Rv[i, cpos[c]]) else 0.0) for c in overlay)
        cst = c_bp / 1e4
        tot_cost += cst
        rp = rp_core + ro - cst
        out_r.append(rp)
        g1 = 1.0 + rp_core
        if g1 > 0:
            w = pd.Series(w.to_numpy() * (1.0 + x) / g1, index=core)
    r = pd.Series(out_r, index=idx)
    return {"r": r, "g": np.log1p(r.clip(lower=-0.999999)), "weights": W, "turnover": tot_to, "cost": tot_cost}


# ============================================================================================ inference
def cbb_idx(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    k = int(math.ceil(n / block))
    st = rng.integers(0, n, size=k)
    return (st[:, None] + np.arange(block)[None, :]).ravel()[:n] % n


def sharpe_ex(x: np.ndarray, rf: np.ndarray) -> float:
    e = x - rf
    s = e.std(ddof=1)
    return float(e.mean() / s * math.sqrt(ANN)) if s > 0 else 0.0


def paired_sharpe_test(a: np.ndarray, b: np.ndarray, rf: np.ndarray, B: int = 5000, block: int = 10, seed: int = 20261209) -> dict:
    """Sharpe(a) - Sharpe(b) with a circular block bootstrap of the paired days; one-sided p for > 0."""
    a, b, rf = (np.asarray(v, float) for v in (a, b, rf))
    d0 = sharpe_ex(a, rf) - sharpe_ex(b, rf)
    rng = np.random.default_rng(seed)
    n = len(a)
    ds = np.empty(B)
    for j in range(B):
        ii = cbb_idx(n, block, rng)
        ds[j] = sharpe_ex(a[ii], rf[ii]) - sharpe_ex(b[ii], rf[ii])
    return {"diff": d0, "p": float((1 + (ds <= 0).sum()) / (1 + B)), "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], "n": n}


def corr_ci(a: np.ndarray, b: np.ndarray, B: int = 2000, block: int = 10, seed: int = 20261209) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    r0 = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(B):
        ii = cbb_idx(len(a), block, rng)
        if a[ii].std() > 0 and b[ii].std() > 0:
            rs.append(np.corrcoef(a[ii], b[ii])[0, 1])
    return {"corr": r0, "ci": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))], "n": len(a)}


def nw_mean_t(x: np.ndarray, lag: int = 5) -> dict:
    """Mean with a Newey-West t (Bartlett, `lag`)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 5:
        return {"mean": float(x.mean()) if n else None, "t": None, "n": n}
    e = x - x.mean()
    v = e @ e / n
    for L in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - L / (lag + 1)) * (e[L:] @ e[:-L]) / n
    se = math.sqrt(max(v, 1e-30) / n)
    return {"mean": float(x.mean()), "t": float(x.mean() / se), "n": n}
