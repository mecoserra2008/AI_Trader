"""SPREADSC pure pieces (unit-tested in tests/test_spreadsc.py).

* weight schemes on a covariance matrix S (long-only, sum <= 1, per-sleeve cap): EW, inverse vol, ERC, HRP, minimum variance,
  maximum diversification ratio; `cap_project` for the schemes that do not take the cap inside an optimiser;
* `target_weights(R_past, ...)`: the allocation on a rebalance day from PAST returns only (the walk-forward contract);
* `backtest(R, rf, ...)`: monthly-rebalanced drift backtest with turnover costs, optional vol target (gross <= 2), daily
  start-of-day weights and per-sleeve contributions for attribution;
* effective number of bets (eigenvalue participation ratio and entropy) and the diversification ratio.

Conventions as BLEND (blend.core): R = daily SIMPLE returns, NaN = sleeve not live; annualisation 365; cash earns the T-bill.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from ai_trader.research.blend import core as B

ANN = 365
CAP = 0.40


# ============================================================================================ caps and schemes
def cap_project(w: np.ndarray, cap: float = CAP) -> np.ndarray:
    """Scale w to sum 1, then clip at `cap` and hand the excess to the uncapped sleeves in proportion to their weights,
    until no weight exceeds the cap. If n * cap < 1 every sleeve ends at the cap and the rest (1 - n cap) stays in cash."""
    w = np.clip(np.asarray(w, float), 0.0, None)
    n = len(w)
    if n == 0:
        return w
    if w.sum() <= 0:
        w = np.full(n, 1.0 / n)
    w = w / w.sum()
    if n * cap <= 1.0 + 1e-12:
        return np.full(n, cap)
    for _ in range(4 * n):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = w < cap - 1e-12
        if not free.any() or w[free].sum() <= 0:
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def w_ew(S: np.ndarray, cap: float = CAP) -> np.ndarray:
    return cap_project(np.ones(S.shape[0]), cap)


def w_iv(S: np.ndarray, cap: float = CAP) -> np.ndarray:
    return cap_project(1.0 / np.sqrt(np.maximum(np.diag(S), 1e-18)), cap)


def w_erc(S: np.ndarray, cap: float = CAP) -> np.ndarray:
    """BLEND's ERC (Griveau-Billion / Roncalli coordinate descent), then the cap projection."""
    return cap_project(B.w_erc(S), cap)


def _cluster_var(S: np.ndarray, idx: list[int]) -> float:
    s = S[np.ix_(idx, idx)]
    iv = 1.0 / np.maximum(np.diag(s), 1e-18)
    iv /= iv.sum()
    return float(iv @ s @ iv)


def hrp_raw(S: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity (Lopez de Prado 2016): single linkage on the correlation distance sqrt(0.5 (1 - rho)),
    quasi-diagonal (dendrogram leaf) order, recursive bisection with inverse-variance cluster variances. Sum 1, no cap."""
    n = S.shape[0]
    if n == 1:
        return np.ones(1)
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    sd = np.sqrt(np.maximum(np.diag(S), 1e-18))
    C = np.clip(S / np.outer(sd, sd), -1.0, 1.0)
    D = np.sqrt(np.clip(0.5 * (1.0 - C), 0.0, None))
    np.fill_diagonal(D, 0.0)
    order = [int(i) for i in leaves_list(linkage(squareform(D, checks=False), "single"))]
    w = np.ones(n)
    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) < 2:
                continue
            h = len(c) // 2
            c1, c2 = c[:h], c[h:]
            v1, v2 = _cluster_var(S, c1), _cluster_var(S, c2)
            a = 1.0 - v1 / (v1 + v2)
            w[c1] *= a
            w[c2] *= 1.0 - a
            nxt += [c1, c2]
        clusters = nxt
    return w / w.sum()


def w_hrp(S: np.ndarray, cap: float = CAP) -> np.ndarray:
    return cap_project(hrp_raw(S), cap)


def _slsqp(obj: Callable, jac: Callable | None, x0: np.ndarray, cap: float) -> np.ndarray:
    from scipy.optimize import minimize

    n = len(x0)
    tot = min(1.0, n * cap)
    res = minimize(obj, x0, jac=jac, method="SLSQP", bounds=[(0.0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - tot}], options={"maxiter": 1000, "ftol": 1e-15})
    w = np.clip(res.x if res.success else x0, 0.0, cap)
    return w * (tot / w.sum()) if w.sum() > 0 else x0


def w_mv(S: np.ndarray, cap: float = CAP) -> np.ndarray:
    """Long-only minimum variance with the cap inside the optimiser (SLSQP from the capped inverse-variance start)."""
    n = S.shape[0]
    if n * cap <= 1.0 + 1e-12:
        return np.full(n, cap)
    A = S / float(np.mean(np.diag(S)))
    x0 = cap_project(1.0 / np.maximum(np.diag(A), 1e-12), cap)
    return _slsqp(lambda w: w @ A @ w, lambda w: 2 * A @ w, x0, cap)


def div_ratio(w: np.ndarray, S: np.ndarray) -> float:
    """Diversification ratio w' sigma / sqrt(w' S w) (Choueifaty-Coignard 2008); 1 for a single asset."""
    sd = np.sqrt(np.maximum(np.diag(S), 0.0))
    pv = math.sqrt(max(float(w @ S @ w), 1e-30))
    return float(w @ sd / pv)


def w_mdr(S: np.ndarray, cap: float = CAP) -> np.ndarray:
    """Long-only maximum diversification ratio with the cap inside the optimiser."""
    n = S.shape[0]
    if n * cap <= 1.0 + 1e-12:
        return np.full(n, cap)
    A = S / float(np.mean(np.diag(S)))
    sd = np.sqrt(np.maximum(np.diag(A), 1e-18))
    x0 = cap_project(1.0 / sd, cap)
    return _slsqp(lambda w: -(w @ sd) / math.sqrt(max(w @ A @ w, 1e-30)), None, x0, cap)


SCHEMES: dict[str, Callable[..., np.ndarray]] = {"EW": w_ew, "IV": w_iv, "ERC": w_erc, "HRP": w_hrp, "MV": w_mv, "MDR": w_mdr}


# ============================================================================================ walk-forward
def eligible(R_past: pd.DataFrame, minp: int = 30) -> list[str]:
    """Sleeves with >= minp past live (non-NaN) days that were live on the last past day."""
    if len(R_past) == 0:
        return []
    cnt = R_past.notna().sum()
    last = R_past.iloc[-1].notna()
    return [c for c in R_past.columns if cnt[c] >= minp and last[c]]


def target_weights(R_past: pd.DataFrame, scheme: str, *, cap: float = CAP, window: int = 90, minp: int = 30,
                   vt: float | None = None, gross_cap: float = 2.0) -> tuple[pd.Series, dict]:
    """Allocation on a rebalance day from `R_past` (rows strictly before that day). Returns the weights over R_past's
    columns (0 for ineligible sleeves) and diagnostics (eligible set, predicted vol, diversification ratio, risk shares).
    Covariance: Ledoit-Wolf on the last `window` rows on which every eligible sleeve was live (zeros filled if fewer than
    `minp` such rows)."""
    out = pd.Series(0.0, index=R_past.columns)
    el = eligible(R_past, minp)
    info: dict = {"eligible": el}
    if not el:
        return out, info
    past = R_past[el].iloc[-window:]
    P = past.dropna()
    if len(P) < minp:
        P = past.fillna(0.0)
    S = B.lw_cov(P.to_numpy()) if len(P) >= minp and len(el) > 1 else np.diag(np.atleast_1d(P.var().to_numpy()))
    w = SCHEMES[scheme](S, cap)
    info["div_ratio"] = div_ratio(w, S) if w.sum() > 0 else None
    pv = math.sqrt(max(float(w @ S @ w), 1e-30) * ANN)
    info["pred_vol_base"] = pv
    if vt is not None and w.sum() > 0:
        w = w * min(vt / pv, gross_cap / float(w.sum()))
    rc = w * (S @ w)
    info["risk_share"] = {c: float(v) for c, v in zip(el, rc / rc.sum() if rc.sum() > 0 else rc, strict=True)}
    info["pred_vol"] = math.sqrt(max(float(w @ S @ w), 1e-30) * ANN)
    out[el] = w
    return out, info


def month_starts(idx: pd.DatetimeIndex) -> set:
    return B.month_starts(idx)


def backtest(R: pd.DataFrame, rf: pd.Series, scheme: str, cost: dict, *, start=None, end=None, cap: float = CAP,
             window: int = 90, minp: int = 30, vt: float | None = None, gross_cap: float = 2.0, cost_mult: float = 1.0) -> dict:
    """Monthly-rebalanced drift backtest. On each rebalance day t (first UTC day of a month, and the first day) the target
    comes from `target_weights(R.iloc[:i])`, i.e. returns up to t-1 only. Costs: cost[col] bp per side x |w_new - w_drift|
    (x cost_mult). Cash (1 - sum w, negative = borrowing) earns / pays the T-bill. Returns the daily simple / log return,
    start-of-day weights, per-sleeve contributions, rebalance diagnostics, turnover and cost totals."""
    R = R.loc[:end] if end is not None else R
    rfs = np.expm1(rf.reindex(R.index).ffill().fillna(0.0)).to_numpy(float)
    idx = R.index if start is None else R.index[R.index >= pd.Timestamp(start)]
    i0 = R.index.get_loc(idx[0])
    rebal = month_starts(idx)
    Rv = R.to_numpy(float)
    cols = list(R.columns)
    cvec = np.array([cost.get(c, 5.5) for c in cols]) * cost_mult
    w = np.zeros(len(cols))
    out_r, Wd, contrib, diag = [], [], [], {}
    tot_to = tot_cost = 0.0
    for k, t in enumerate(idx):
        i = i0 + k
        c_bp = 0.0
        if t in rebal:
            tgt, info = target_weights(R.iloc[:i], scheme, cap=cap, window=window, minp=minp, vt=vt, gross_cap=gross_cap)
            tv = tgt.to_numpy(float)
            to = np.abs(tv - w)
            c_bp = float(to @ cvec)
            tot_to += float(to.sum())
            w = tv
            diag[str(t.date())] = {**info, "w": {c: float(v) for c, v in zip(cols, w, strict=True) if v != 0}}
        x = np.where(np.isfinite(Rv[i]), Rv[i], 0.0)
        cash = 1.0 - float(w.sum())
        ci = w * x
        rp_g = float(ci.sum()) + cash * rfs[i]
        cst = c_bp / 1e4
        tot_cost += cst
        out_r.append(rp_g - cst)
        Wd.append(w.copy())
        contrib.append(np.r_[ci, cash * rfs[i], -cst])
        g1 = 1.0 + rp_g
        if g1 > 0:
            w = w * (1.0 + x) / g1
    r = pd.Series(out_r, index=idx)
    return {"r": r, "g": np.log1p(r.clip(lower=-0.999999)), "W": pd.DataFrame(Wd, index=idx, columns=cols),
            "contrib": pd.DataFrame(contrib, index=idx, columns=cols + ["_cash", "_cost"]), "diag": diag,
            "turnover": tot_to, "cost": tot_cost, "years": len(idx) / ANN}


# ============================================================================================ effective bets
def enb(C: np.ndarray) -> dict:
    """Effective number of bets of a correlation matrix: participation ratio (sum l)^2 / sum l^2 and the exponential of
    the eigenvalue entropy (Roy-Vetterli effective rank), with the eigenvalues."""
    C = np.asarray(C, float)
    lam = np.clip(np.linalg.eigvalsh(C), 0.0, None)[::-1]
    p = lam / lam.sum()
    pz = p[p > 0]
    return {"k": len(lam), "pr": float(lam.sum() ** 2 / (lam**2).sum()), "entropy": float(math.exp(-(pz * np.log(pz)).sum())),
            "eig": [float(v) for v in lam], "top_share": float(p[0])}
