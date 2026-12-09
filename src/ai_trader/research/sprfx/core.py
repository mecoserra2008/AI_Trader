"""SPRFX core: the cash and perp panels for s = log(P_CL / P_BZ), ADL / ECM, factor regressions, breaks, rules, metrics.

Registered in research/hypotheses_pending/SPRFX.yaml (H-SPRFX-1..12) before any number was computed.

Conventions
  s(t)      = log CL(t) - log BZ(t); long spread = long CL / short BZ.
  ds(t)     = roll-clean change of s: NaN on a day either leg's front contract rolls (SPRGB exchange-rule calendar).
  ds_raw(t) = the raw change of the front-continuous s, roll days included. Sum over roll days = the roll-gap differential;
              a rolled holder of the spread earns sum(ds) and is paid -sum(roll-day ds_raw) as roll yield (when s is bounded).
  r_oil(t)  = mean of the two roll-clean leg log returns.
Dollar P&L uses simple leg returns exp(r) - 1 (bp of one leg's notional = $ per $10k leg).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.sprfx import data as D
from ai_trader.research.sprgb import core as SG

CUT = pd.Timestamp("2026-07-01")
Y16 = pd.Timestamp("2016-01-01")
ERAS = (("2007-2010", "2007-07-01", "2011-01-01"), ("2011-2015 export ban", "2011-01-01", "2016-01-01"),
        ("2016-2019", "2016-01-01", "2020-01-01"), ("2020", "2020-01-01", "2021-01-01"), ("2021", "2021-01-01", "2022-01-01"),
        ("2022", "2022-01-01", "2023-01-01"), ("2023-2025", "2023-01-01", "2026-01-01"), ("2026H1", "2026-01-01", "2026-07-01"),
        ("holdout 2026H2", "2026-07-01", "2027-01-01"))
COST = {"MT": 2.0 + 3.75, "TT": 3.75 + 3.75}  # bp per unit change of the spread position (both legs, one fill each)


# ====================================================================== panels
def cash_panel() -> pd.DataFrame:
    cl, bz = D.daily("CL=F"), D.daily("BZ=F")
    d = pd.DataFrame({"cl": cl, "bz": bz}).dropna()
    d = d[(d.cl > 0) & (d.bz > 0) & (d.index >= "2007-07-30")]  # drops CL=F -37.63 on 2020-04-20
    fm = SG.front_months(pd.DatetimeIndex(d.index))
    d["m_cl"], d["m_bz"] = fm.cl.values, fm.bz.values
    d["roll_cl"] = d.m_cl.diff().fillna(0) != 0
    d["roll_bz"] = d.m_bz.diff().fillna(0) != 0
    d["roll"] = d.roll_cl | d.roll_bz
    d["s"] = np.log(d.cl / d.bz)
    d["usd"] = d.cl - d.bz
    rcl, rbz = np.log(d.cl).diff(), np.log(d.bz).diff()
    d["ds_raw"] = rcl - rbz
    d["r_cl"] = rcl.where(~d.roll)
    d["r_bz"] = rbz.where(~d.roll)
    d["ds"] = d.ds_raw.where(~d.roll)
    d["r_oil"] = 0.5 * (d.r_cl + d.r_bz)
    # robustness: yfinance's own roll is fuzzy by a day, so the gap can land on the day before / after the rule roll day
    near = d.roll | d.roll.shift(-1, fill_value=False) | d.roll.shift(1, fill_value=False)
    d["roll_win"] = near
    d["ds_w"] = d.ds_raw.where(~near)
    d["same_month"] = d.m_cl == d.m_bz
    # macro factors on their own calendars, aligned by date
    for tk, nm in (("DX-Y.NYB", "r_dxy"), ("^GSPC", "r_spx"), ("^OVX", "d_ovx")):
        x = np.log(D.daily(tk)).diff()
        d[nm] = x.reindex(d.index)
    d["ovx"] = D.daily("^OVX").reindex(d.index)
    c1, c2 = D.daily("RCLC1"), D.daily("RCLC2")
    d["slope"] = np.log(c1 / c2).reindex(d.index)  # > 0 backwardation (WTI)
    # point-in-time shock flags (expanding sd through t-1, min 250 obs)
    sig = d.r_oil.expanding(min_periods=250).std().shift(1)
    d["sig_oil"] = sig
    d["shock_up"] = (d.r_oil > 2 * sig).astype(float).where(sig.notna() & d.r_oil.notna())
    d["shock_dn"] = (d.r_oil < -2 * sig).astype(float).where(sig.notna() & d.r_oil.notna())
    # momentum from the roll-clean cumulative spread (roll days contribute 0), known at close t
    cum = d.ds.fillna(0).cumsum()
    for L in (5, 20, 60):
        d[f"sgn{L}"] = np.sign(cum - cum.shift(L))
    m, sd = d.s.rolling(60).mean(), d.s.rolling(60).std()
    d["z60"] = (d.s - m) / sd
    # vol-standardised base return u_j = ds_j / sigma_{j-1} (EWMA hl 20 of ds^2 through j-1), 0 on roll days
    v = (d.ds.fillna(0) ** 2).ewm(halflife=20, min_periods=60).mean()
    d["sig_ds"] = np.sqrt(v).shift(1)
    d["u"] = (d.ds / d.sig_ds).fillna(0.0).where(d.sig_ds.notna())
    return d


def perp_hourly() -> pd.DataFrame:
    """Hourly marks (last 5 m close in each hour) for CLUSDT / BZUSDT and their indices, plus funding per hour."""
    cols = {}
    for sym, nm in (("CLUSDT", "cl"), ("BZUSDT", "bz")):
        for kind, suf in (("last", ""), ("index", "_idx")):
            k = D.perp(sym, kind)
            cols[nm + suf] = k.close.astype(float).resample("1h", label="left", closed="left").last()
    h = pd.DataFrame(cols).dropna()
    for sym, nm in (("CLUSDT", "f_cl"), ("BZUSDT", "f_bz")):
        f = D.funding(sym)
        f.index = f.index.floor("1h")
        h[nm] = f.groupby(level=0).sum().reindex(h.index).fillna(0.0)
    h["s"] = np.log(h.cl / h.bz)
    h["s_idx"] = np.log(h.cl_idx / h.bz_idx)
    h["ds"] = h.s.diff()
    h["r_cl"] = np.log(h.cl).diff()
    h["r_bz"] = np.log(h.bz).diff()
    h["fd"] = h.f_bz - h.f_cl  # funding paid to long CL / short BZ per unit notional of each leg, at that hour
    t = h.index
    wd, hr = t.dayofweek, t.hour
    # CME Globex energy session (approx, UTC): Sun 23:00 -> Fri 21:00 with a 21-22 UTC daily break
    closed = (wd == 5) | ((wd == 6) & (hr < 23)) | ((wd == 4) & (hr >= 21)) | (hr == 21)
    h["session"] = ~closed
    return h


# ====================================================================== regression helpers
def nw(y: np.ndarray, X: np.ndarray, lag: int | None = None) -> dict:
    y, X = np.asarray(y, float), np.asarray(X, float)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    o = G.ols(y, X)
    L = G.nw_auto_lag(len(y)) if lag is None else lag
    V = G.hac_cov(X, o["resid"], o["XtX_inv"], L)
    se = np.sqrt(np.maximum(np.diag(V), 0))
    return {"beta": o["beta"], "se": se, "t": o["beta"] / np.where(se > 0, se, np.nan), "V": V, "r2": o["r2"], "n": int(len(y)),
            "resid": o["resid"], "k": X.shape[1], "lag": L}


def wald(r: dict, idx: list[int]) -> dict:
    from scipy.stats import chi2

    if not idx:
        return {"W": float("nan"), "df": 0, "p": float("nan")}
    b = r["beta"][idx]
    V = r["V"][np.ix_(idx, idx)]
    W = float(b @ np.linalg.pinv(V) @ b)
    return {"W": W, "df": len(idx), "p": float(chi2.sf(W, len(idx)))}


def lagmat(df: pd.DataFrame, y: str, x: str | None, p: int, k: int, ecm: str | None = None, lag0: bool = True) -> tuple:
    """Design for y_t on [1, y_{t-1..t-p}, x_{t-j} for j in (0 if lag0 else 1)..k, (ecm level)_{t-1}].
    Lagged values on excluded (roll / session-gap) days enter as 0, so one excluded day does not delete the next p + k rows;
    the target and the contemporaneous x stay NaN there (those rows drop)."""
    cols, names = [np.ones(len(df))], ["const"]
    yf = df[y].fillna(0.0).where(np.arange(len(df)) > 0)
    for i in range(1, p + 1):
        cols.append(yf.shift(i).to_numpy())
        names.append(f"{y}_l{i}")
    if x is not None:
        xf = df[x].fillna(0.0)
        for j in range(0 if lag0 else 1, k + 1):
            cols.append((df[x] if j == 0 else xf.shift(j)).to_numpy())
            names.append(f"{x}_l{j}")
    if ecm:
        cols.append(df[ecm].shift(1).to_numpy())
        names.append(f"{ecm}_l1")
    return df[y].to_numpy(float), np.column_stack(cols), names


def bic_select(df: pd.DataFrame, y: str, x: str, pmax: int = 5, kmax: int = 10) -> dict:
    """BIC over (p, k) on a common sample (rows complete at the largest lags)."""
    yv, Xf, _ = lagmat(df, y, x, pmax, kmax)
    ok = np.isfinite(yv) & np.all(np.isfinite(Xf), axis=1)
    best, grid = None, []
    for p in range(pmax + 1):
        for k in range(-1, kmax + 1):  # k = -1: no oil term at all
            yy, X, _ = lagmat(df, y, x if k >= 0 else None, p, max(k, 0))
            yy, X = yy[ok], X[ok]
            o = G.ols(yy, X)
            n = len(yy)
            b = n * math.log(float(o["resid"] @ o["resid"]) / n) + X.shape[1] * math.log(n)
            grid.append((p, k, b))
            if best is None or b < best[2]:
                best = (p, k, b)
    return {"p": best[0], "k": best[1], "bic": best[2], "n": int(ok.sum())}


def dyn_multipliers(a: np.ndarray, b: np.ndarray, H: int = 20) -> np.ndarray:
    """Dynamic multipliers of y on x from y_t = sum a_i y_{t-i} + sum_j b_j x_{t-j}: m_h = b_h + sum_i a_i m_{h-i}."""
    m = np.zeros(H + 1)
    for h in range(H + 1):
        m[h] = (b[h] if h < len(b) else 0.0) + sum(a[i - 1] * m[h - i] for i in range(1, len(a) + 1) if h - i >= 0)
    return m


# ====================================================================== metrics and rules
def metrics(pnl: np.ndarray, pos: np.ndarray | None = None, periods: int = 252) -> dict:
    """pnl: per-period simple return on one leg's notional (fraction). Equity compounds on that notional."""
    x = np.asarray(pnl, float)
    x = np.where(np.isfinite(x), x, 0.0)
    n = len(x)
    if n < 5:
        return {"n": n}
    eq = np.cumprod(1 + x)
    yrs = n / periods
    cagr = float(eq[-1] ** (1 / yrs) - 1) if eq[-1] > 0 else -1.0
    vol = float(x.std(ddof=1) * math.sqrt(periods))
    sh = float(x.mean() / x.std(ddof=1) * math.sqrt(periods)) if x.std(ddof=1) > 0 else 0.0
    dn = x[x < 0]
    sortino = float(x.mean() / math.sqrt(np.mean(np.minimum(x, 0) ** 2)) * math.sqrt(periods)) if len(dn) else float("nan")
    peak = np.maximum.accumulate(np.r_[1.0, eq])
    mdd = float(np.max(1 - np.r_[1.0, eq] / peak))
    out = {"n": n, "cagr": cagr, "vol": vol, "sharpe": sh, "sortino": sortino, "maxdd": mdd,
           "calmar": float(cagr / mdd) if mdd > 0 else float("nan"), "total": float(eq[-1] - 1), "mean_bp": float(1e4 * x.mean())}
    if pos is not None:
        p = np.asarray(pos, float)
        p = np.where(np.isfinite(p), p, 0.0)
        held = np.r_[0.0, p[:-1]] != 0
        out["hit"] = float(np.mean(x[held] > 0)) if held.any() else float("nan")
        out["trades"] = int(np.sum(np.abs(np.diff(np.r_[0.0, p])) > 0))
        out["exposure"] = float(np.mean(held))
    return out


def book(d: pd.DataFrame, pos: pd.Series, cost_bp: float) -> pd.Series:
    """Daily P&L (fraction of one leg's notional): position decided at close t earns the t+1 spread return in simple leg
    terms; 0 on roll days (no roll gap is ever earned); cost on every change of position."""
    R = (np.expm1(d.r_cl) - np.expm1(d.r_bz)).where(~d.roll, 0.0).fillna(0.0)
    p = pos.reindex(d.index).fillna(0.0)
    gross = p.shift(1).fillna(0.0) * R
    tc = p.diff().abs().fillna(p.abs()) * cost_bp * 1e-4
    return gross - tc


def rule_positions(d: pd.DataFrame) -> dict[str, pd.Series]:
    out = {"R0_static": pd.Series(1.0, index=d.index)}
    cum = d.ds.fillna(0).cumsum()
    for L in (20, 60):
        out[f"R1_mom{L}"] = np.sign(cum - cum.shift(L)).fillna(0.0)
    for H in (1, 5):
        out[f"R2_shock_h{H}"] = shock_rule(d, H)
    out["R3_carry"] = carry_rule(d)
    return out


def shock_rule(d: pd.DataFrame, H: int, min_obs: int = 10) -> pd.Series:
    """After a 2-sigma oil day t (sign q), hold sign(mean of the H-day forward roll-clean ds after past same-sign shocks
    whose windows ended by t) for H days. Purged: only complete past windows enter the mean."""
    n = len(d)
    ds = d.ds.fillna(0).to_numpy()
    fwd = np.array([ds[i + 1:i + 1 + H].sum() if i + H < n else np.nan for i in range(n)])
    up, dn = d.shock_up.fillna(0).to_numpy() > 0, d.shock_dn.fillna(0).to_numpy() > 0
    pos = np.zeros(n)
    hist = {1: [], -1: []}  # (end index, fwd)
    hold_until, cur = -1, 0.0
    for t in range(n):
        q = 1 if up[t] else -1 if dn[t] else 0
        if q:
            past = [f for (e, f) in hist[q] if e <= t]
            if len(past) >= min_obs:
                m = float(np.mean(past))
                cur, hold_until = float(np.sign(m)), t + H
            if np.isfinite(fwd[t]):
                hist[q].append((t + H, fwd[t]))
        pos[t] = cur if t < hold_until else 0.0
        if t >= hold_until:
            cur = 0.0
    return pd.Series(pos, index=d.index)


def carry_rule(d: pd.DataFrame) -> pd.Series:
    """Long the spread only when the trailing roll-yield differential favours it: carry_hat = -(sum of ds_raw over the
    last three CL roll days + the last three BZ roll days) / 3 per month; position 1 if carry_hat > 0 else 0."""
    n = len(d)
    rc, rb, dr = d.roll_cl.to_numpy(), d.roll_bz.to_numpy(), d.ds_raw.fillna(0).to_numpy()
    lc, lb = [], []
    pos = np.zeros(n)
    for t in range(n):
        if rc[t]:
            lc.append(dr[t])
        if rb[t]:
            lb.append(dr[t])
        if len(lc) >= 3 and len(lb) >= 3:
            pos[t] = 1.0 if -(sum(lc[-3:]) + sum(lb[-3:])) / 3 > 0 else 0.0
    return pd.Series(pos, index=d.index)


def folds_select(streams: dict[str, pd.Series], is_mask: np.ndarray, K: int = 6, embargo: int = 5) -> dict:
    """Blocked K folds on in-sample days: pick the rule with the best training Sharpe (embargo days around the test block
    removed from training), score it on the test block."""
    names = list(streams)
    M = np.column_stack([streams[k].to_numpy() for k in names])
    idx = np.flatnonzero(is_mask)
    blocks = np.array_split(idx, K)

    def sr(x: np.ndarray) -> float:
        return float(x.mean() / x.std(ddof=1) * math.sqrt(252)) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0

    out, chosen = [], []
    for b in blocks:
        lo, hi = b[0] - embargo, b[-1] + embargo
        tr = idx[(idx < lo) | (idx > hi)]
        j = int(np.argmax([sr(M[tr, c]) for c in range(len(names))]))
        chosen.append(names[j])
        out.append({"test_start": int(b[0]), "rule": names[j], "sharpe": sr(M[b, j]), "pnl_bp": float(1e4 * M[b, j].sum())})
    best_is = names[int(np.argmax([sr(M[idx, c]) for c in range(len(names))]))]
    return {"folds": out, "median_oos_sharpe": float(np.median([f["sharpe"] for f in out])),
            "pct_pos": float(np.mean([f["pnl_bp"] > 0 for f in out])), "best_on_all_is": best_is,
            "per_rule_is_sharpe": {k: sr(M[idx, c]) for c, k in enumerate(names)}}
