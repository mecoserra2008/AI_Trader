"""RGM core: point-in-time regime labels and fixed cross-asset strategies (pure functions, no I/O).

Spec: research/hypotheses_pending/RGM.yaml (registered 2026-12-17 before any result). Everything here is deterministic and
uses only data up to the label / signal date:

  * `returns`, `ewma_sigma`, `zscore`, `bloc_scores` - log returns, EWMA vol (com 60), vol-standardised h-day returns.
  * `regime_A/B/C/D` - the four registered definitions of "equities + metals up, oil down".
  * `trend`, `strategy_weights` - S1..S5 raw weights at signal dates.
  * `vol_target`, `backtest` - 10% ex-ante vol target, one-day implementation lag, per-asset one-way costs.
  * `spells`, `transition` - regime frequency / persistence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COM = 60
LIVE_N = 252
EMA_PAIRS = ((8, 24), (16, 48), (32, 96))
TARGET_VOL = 0.10
GROSS_CAP = 4.0
SHRINK = 0.2
COV_WIN = 252


# ------------------------------------------------------------------------------------------------------------ features
def returns(px: pd.DataFrame) -> pd.DataFrame:
    """Log returns on each column's own observed dates (no forward fill across gaps; a gap day's return spans the gap)."""
    out = {}
    for c in px:
        s = px[c].dropna()
        out[c] = np.log(s).diff()
    return pd.DataFrame(out).reindex(px.index)


def ewma_sigma(r: pd.DataFrame, com: int = COM) -> pd.DataFrame:
    """Daily EWMA vol using returns up to and including t (known at close t)."""
    return np.sqrt((r ** 2).ewm(com=com, ignore_na=True, min_periods=20).mean())


def live_mask(r: pd.DataFrame, n: int = LIVE_N) -> pd.DataFrame:
    return r.notna().cumsum() >= n


def zscore(r: pd.DataFrame, sig: pd.DataFrame, h: int, live: pd.DataFrame) -> pd.DataFrame:
    s = r.fillna(0.0).rolling(h, min_periods=h).sum()
    return (s / (sig * np.sqrt(h))).where(live)


def bloc_scores(z: pd.DataFrame, blocs: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame({b: z[[c for c in cols if c in z]].mean(axis=1, skipna=True) for b, cols in blocs.items()})


def std_returns(r: pd.DataFrame, sig: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """u_{i,t} = r_{i,t} / sigma_{i,t-1} (ex-ante standardised)."""
    return (r / sig.shift(1)).where(live)


# ------------------------------------------------------------------------------------------------------------ regimes
def regime_A(Z63: pd.DataFrame) -> pd.Series:
    on = (Z63["EQ"] > 0) & (Z63["MET"] > 0) & (Z63["OIL"] < 0)
    return on.where(Z63.notna().all(axis=1)).rename("A")


def regime_B(Z21: pd.DataFrame, Z63: pd.DataFrame, Z126: pd.DataFrame, thr: float = 0.5) -> pd.Series:
    M = (Z21 + Z63 + Z126) / 3.0
    on = (M["EQ"] > thr) & (M["MET"] > thr) & (M["OIL"] < -thr)
    return on.where(M.notna().all(axis=1)).rename("B")


def regime_C(u: pd.DataFrame, blocs: dict[str, list[str]], Z63: pd.DataFrame, rho_min: float = 0.2,
             win: int = 63) -> pd.Series:
    bu = pd.DataFrame({b: u[[c for c in cols if c in u]].mean(axis=1, skipna=True) for b, cols in blocs.items()})
    rho = bu["EQ"].rolling(win, min_periods=int(0.8 * win)).corr(bu["MET"])
    on = (rho > rho_min) & ((Z63["EQ"] + Z63["MET"]) > 0) & (Z63["OIL"] < 0)
    ok = rho.notna() & Z63.notna().all(axis=1)
    return on.where(ok).rename("C")


def regime_D(u: pd.DataFrame, blocs: dict[str, list[str]], Z63: pd.DataFrame, win: int = 252, h: int = 63,
             min_obs: int = 200) -> tuple[pd.Series, pd.DataFrame]:
    """PCA regime. Returns (ON series, PC1 loadings by date)."""
    U = u.to_numpy(float)
    cols = list(u.columns)
    eq = [cols.index(c) for c in blocs["EQ"] if c in cols]
    met = [cols.index(c) for c in blocs["MET"] if c in cols]
    n = len(U)
    on = np.full(n, np.nan)
    load = np.full((n, len(cols)), np.nan)
    cs = np.vstack([np.zeros((1, len(cols))), np.nancumsum(np.nan_to_num(U), axis=0)])
    z_oil = Z63["OIL"].to_numpy(float)
    for t in range(win, n):
        W = U[t - win + 1: t + 1]
        okc = np.isfinite(W).sum(axis=0) >= min_obs
        if okc.sum() < 3 or not okc[eq].any() or not okc[met].any():
            continue
        X = W[:, okc]
        rows = np.isfinite(X).all(axis=1)
        X = X[rows]
        if len(X) < min_obs:
            continue
        C = np.corrcoef(X, rowvar=False)
        vals, vecs = np.linalg.eigh(C)
        v = np.zeros(len(cols))
        v[okc] = vecs[:, -1]
        eq_ok = [i for i in eq if okc[i]]
        met_ok = [i for i in met if okc[i]]
        if v[eq_ok].mean() < 0:
            v = -v
        load[t] = v
        f = float(((cs[t + 1] - cs[t + 1 - h]) * v).sum())   # PC1 portfolio, trailing h-day standardised return
        if not np.isfinite(z_oil[t]):
            continue
        on[t] = float(v[met_ok].mean() > 0 and f > 0 and z_oil[t] < 0)
    s = pd.Series(on, index=u.index, name="D")
    return s.map({1.0: True, 0.0: False}), pd.DataFrame(load, index=u.index, columns=cols)


# ------------------------------------------------------------------------------------------------------------ strategies
def trend(logp: pd.Series, pairs=EMA_PAIRS) -> pd.Series:
    """T in [-1, 1]: mean of sign(EMA_f - EMA_s) on log price."""
    s = logp.dropna()
    acc = []
    for f, sl in pairs:
        d = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
        acc.append(np.sign(d))
    T = sum(acc) / len(acc)
    T.iloc[: max(sl for _, sl in pairs)] = np.nan
    return T.reindex(logp.index).ffill(limit=5)


def strategy_weights(name: str, px: pd.DataFrame, sig: pd.DataFrame, live: pd.DataFrame, z126: pd.DataFrame,
                     blocs: dict[str, list[str]]) -> pd.DataFrame:
    """Raw (pre vol-target) weights per date for S1..S5 (registered definitions)."""
    lp = np.log(px.ffill(limit=5))
    W = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    inv = (1.0 / sig).where(live)
    riskmet = [c for c in blocs["EQ"] + blocs["MET"] if c in px]
    if name == "S1":
        for c in riskmet:
            W[c] = (trend(lp[c]).clip(lower=0) * inv[c]).fillna(0.0)
    elif name == "S2":
        ratio = lp["GLD"] - lp["USO"]
        s = trend(ratio)
        W["GLD"] = (s * inv["GLD"]).fillna(0.0)
        W["USO"] = (-s * inv["USO"]).fillna(0.0)
        both = live["GLD"] & live["USO"]
        W.loc[~both, ["GLD", "USO"]] = 0.0
    elif name == "S3":
        for c in riskmet:
            W[c] = inv[c].fillna(0.0)
        T = trend(lp["USO"])
        W["USO"] = (-(T < 0).astype(float) * inv["USO"]).fillna(0.0)
    elif name == "S4":
        z = z126.where(live)
        r = z.rank(axis=1, ascending=False)
        nlive = z.notna().sum(axis=1)
        top = (r <= 2) & (nlive >= 4).to_numpy()[:, None]
        bot = (r > (nlive - 2).to_numpy()[:, None]) & (nlive >= 4).to_numpy()[:, None]
        W = (top.astype(float) - bot.astype(float)) * inv.fillna(0.0)
    elif name == "S5":
        T = trend(lp["USO"])
        W["USO"] = (-(-T).clip(lower=0) * inv["USO"]).fillna(0.0)
    else:
        raise ValueError(name)
    return W.fillna(0.0)


def week_end_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("W-FRI")).max().values)


def ewma_cov(R: np.ndarray, com: int = COM) -> np.ndarray:
    lam = com / (1.0 + com)
    n = len(R)
    w = lam ** np.arange(n - 1, -1, -1)
    w = w / w.sum()
    X = np.nan_to_num(R)
    S = (X * w[:, None]).T @ X
    return (1 - SHRINK) * S + SHRINK * np.diag(np.diag(S))


def vol_target(W: pd.DataFrame, r: pd.DataFrame, dates: pd.DatetimeIndex, target: float = TARGET_VOL,
               cap: float = GROSS_CAP) -> pd.DataFrame:
    """Scale raw weights at `dates` to `target` annualised ex-ante vol (EWMA cov on the last COV_WIN days up to t)."""
    R = r.to_numpy(float)
    pos = r.index.get_indexer(dates)
    out = pd.DataFrame(0.0, index=dates, columns=W.columns)
    Wd = W.reindex(dates).to_numpy(float)
    for k, (t, x) in enumerate(zip(pos, Wd)):
        if t < 60 or not np.any(x):
            continue
        S = ewma_cov(R[max(0, t - COV_WIN + 1): t + 1])
        v = float(x @ S @ x) * 252
        if v <= 0:
            continue
        y = x * target / np.sqrt(v)
        g = np.abs(y).sum()
        if g > cap:
            y = y * cap / g
        out.iloc[k] = y
    return out


def backtest(Wsig: pd.DataFrame, r: pd.DataFrame, cost_bp: dict[str, float], lag: int = 2) -> pd.DataFrame:
    """Daily P&L. Weights set at signal close t earn r from t+lag (lag 2 = trade at close t+1, earn t+1 -> t+2).

    Returns frame with gross, cost, net and gross exposure.
    """
    H = Wsig.reindex(r.index).ffill().fillna(0.0)
    Hl = H.shift(lag).fillna(0.0)
    gross = (Hl * r.fillna(0.0)).sum(axis=1)
    c = pd.Series({k: cost_bp.get(k, 20.0) / 1e4 for k in r.columns})
    turn = Hl.diff().abs()
    turn.iloc[0] = Hl.iloc[0].abs()
    cost = (turn * c).sum(axis=1)
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "expo": Hl.abs().sum(axis=1)})


def propagate(on_sig: pd.Series, idx: pd.DatetimeIndex, lag: int = 2) -> pd.Series:
    """Regime label at signal dates carried to the P&L days it governs (same timing as `backtest`)."""
    return on_sig.astype(float).reindex(idx).ffill().shift(lag)


# ------------------------------------------------------------------------------------------------------------ persistence
def spells(on: pd.Series) -> pd.DataFrame:
    s = on.dropna().astype(bool)
    if s.empty:
        return pd.DataFrame(columns=["start", "end", "days"])
    grp = (s != s.shift()).cumsum()
    rows = []
    for _, g in s.groupby(grp):
        if g.iloc[0]:
            rows.append({"start": g.index[0], "end": g.index[-1], "days": len(g)})
    return pd.DataFrame(rows)


def transition(on: pd.Series, h: int = 1) -> dict:
    s = on.dropna().astype(bool)
    a = s.to_numpy()
    if len(a) <= h:
        return {}
    x, y = a[:-h], a[h:]
    p_on_on = float(y[x].mean()) if x.any() else np.nan
    p_off_on = float(y[~x].mean()) if (~x).any() else np.nan
    return {"h": h, "p_on_given_on": p_on_on, "p_on_given_off": p_off_on, "base": float(a.mean())}


def regime_stats(on: pd.Series) -> dict:
    s = on.dropna().astype(bool)
    sp = spells(s)
    d = sp["days"] if len(sp) else pd.Series(dtype=float)
    out = {"days": int(len(s)), "frac_on": float(s.mean()) if len(s) else np.nan, "n_spells": int(len(sp)),
           "median_spell": float(d.median()) if len(d) else np.nan, "mean_spell": float(d.mean()) if len(d) else np.nan,
           "p_spell_ge21": float((d >= 21).mean()) if len(d) else np.nan,
           "p_spell_ge63": float((d >= 63).mean()) if len(d) else np.nan,
           "share_days_in_spells_ge21": float(d[d >= 21].sum() / d.sum()) if len(d) else np.nan}
    for h in (1, 5, 21, 63):
        out[f"T{h}"] = transition(s, h)
    return out


# ------------------------------------------------------------------------------------------------------------ inference
def nw_mean(x: pd.Series | np.ndarray, lags: int = 10) -> dict:
    """Mean and Newey-West t (Bartlett kernel)."""
    a = np.asarray(pd.Series(x).dropna(), float)
    n = len(a)
    if n < 10:
        return {"n": n, "mean": float(a.mean()) if n else np.nan, "t": np.nan}
    e = a - a.mean()
    g0 = e @ e / n
    s = g0
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(max(s, 1e-300) / n)
    return {"n": n, "mean": float(a.mean()), "t": float(a.mean() / se)}


def nw_diff(y: pd.Series, d: pd.Series, lags: int = 10) -> dict:
    """OLS y = a + b*d with Newey-West (Bartlett) HAC SE on b (numpy; same estimator as statsmodels HAC, no small-
    sample correction)."""
    df = pd.concat([y.rename("y"), d.rename("d")], axis=1).dropna()
    if len(df) < 30 or df.d.nunique() < 2:
        return {"n": len(df), "b": np.nan, "t": np.nan}
    X = np.column_stack([np.ones(len(df)), df.d.to_numpy(float)])
    Y = df.y.to_numpy(float)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    g = X * (Y - X @ beta)[:, None]
    S = g.T @ g
    for k in range(1, min(lags, len(df) - 1) + 1):
        G = g[k:].T @ g[:-k]
        S += (1 - k / (lags + 1)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return {"n": int(len(df)), "b": float(beta[1]), "t": float(beta[1] / np.sqrt(V[1, 1])), "n_on": int(df.d.sum())}


def perf(x: pd.Series) -> dict:
    a = pd.Series(x).dropna()
    if len(a) < 20 or a.std() == 0:
        return {"n": len(a), "sharpe": np.nan, "ann_ret": np.nan, "ann_vol": np.nan, "maxdd": np.nan, "t": np.nan}
    cum = a.cumsum()
    dd = float((cum - cum.cummax()).min())
    return {"n": int(len(a)), "sharpe": float(a.mean() / a.std() * np.sqrt(252)), "ann_ret": float(a.mean() * 252),
            "ann_vol": float(a.std() * np.sqrt(252)), "maxdd": dd, "t": nw_mean(a)["t"]}


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=lambda k: (np.nan_to_num(p[k], nan=1.0)))
    m = len(keys)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        v = 1.0 if not np.isfinite(p[k]) else min(1.0, (m - i) * p[k])
        run = max(run, v)
        out[k] = run
    return out


def bh(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=lambda k: np.nan_to_num(p[k], nan=1.0))
    m = len(keys)
    adj = [min(1.0, np.nan_to_num(p[k], nan=1.0) * m / (i + 1)) for i, k in enumerate(keys)]
    for i in range(m - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    return dict(zip(keys, adj))
