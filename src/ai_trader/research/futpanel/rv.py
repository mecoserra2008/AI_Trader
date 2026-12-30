"""OSA-FUTRV-AR (primary), its methodology arms, the assumption table and MON-FUTRV (registered in block FUTPANEL).

Primary forecast (per spread, per origin t): expanding OLS of the 20-session tradable change y_s on the raw log-ratio level
x_s over every daily pair fully observed by t (s + 20 <= t; >= 500 pairs), forecast yhat_t = a + b x_t; the random walk
forecasts 0. Clark-West: f = y^2 - (y - yhat)^2 + yhat^2 (MSPE-adjusted, RW nested in AR).
Origins: the global grid (every 20th session of the legs' union calendar from 2005-01-04 / 2026-07-01 / 2027-01-04), each
spread's origin = its last session <= the grid date; excluded when either leg rolls that session, when the window passes
the segment end, or when x / beta / the fit is unavailable.
Pooled test (cw_pool): decisive p = max(Driscoll-Kraay-type NW t on the per-date cross-spread mean (Student t, n - 1 df;
the analytic companion), spread-cluster CR1 t (G - 1 df), stationary date-block bootstrap P*(mean <= 0)).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from . import common as C
from . import data as DA


# ============================================================================ expanding AR (cumulative sums)
def _cums(x: np.ndarray, y: np.ndarray, ok: np.ndarray) -> dict:
    w = ok.astype(float)
    xv, yv = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    return {"n": np.cumsum(w), "sx": np.cumsum(xv), "sy": np.cumsum(yv), "sxx": np.cumsum(xv * xv), "sxy": np.cumsum(xv * yv),
            "syy": np.cumsum(yv * yv)}


def ar_at(cs: dict, k: int) -> tuple:
    """OLS (a, b, n, sd_y, mu, sd_x_around_mu) on pairs with index <= k."""
    if k < 0:
        return (np.nan,) * 6
    n = cs["n"][k]
    if n < C.MIN_TRAIN:
        return (np.nan, np.nan, n, np.nan, np.nan, np.nan)
    sx, sy, sxx, sxy, syy = cs["sx"][k], cs["sy"][k], cs["sxx"][k], cs["sxy"][k], cs["syy"][k]
    vx = sxx - sx * sx / n
    if vx <= 0:
        return (np.nan, np.nan, n, np.nan, np.nan, np.nan)
    b = (sxy - sx * sy / n) / vx
    a = (sy - b * sx) / n
    sdy = math.sqrt(max(syy / n - (sy / n) ** 2, 0.0))
    mu = -a / b if b < 0 else np.nan
    sdx = math.sqrt(max(sxx / n - 2 * mu * sx / n + mu * mu, 0.0)) if np.isfinite(mu) else np.nan
    return (a, b, n, sdy, mu, sdx)


def pairs_ok(S: pd.DataFrame, level: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Training pairs: finite level, target and beta, on or after TRAIN0."""
    return np.isfinite(level) & np.isfinite(y) & np.isfinite(S["beta"].to_numpy()) & (S.index >= pd.Timestamp(C.TRAIN0))


def origin_positions(S: pd.DataFrame, grid: pd.DatetimeIndex, end: str) -> np.ndarray:
    """Spread positions for the grid dates (last session <= date), window end <= `end`, no roll on the origin, unique."""
    idx = S.index
    pos = np.searchsorted(idx.values, grid.values, side="right") - 1
    pos = pos[pos >= 0]
    pos = np.unique(pos)
    endt = pd.Timestamp(end)
    roll = S["roll"].to_numpy(bool)
    keep = []
    for i in pos:
        if i + C.H >= len(idx) or idx[i + C.H] > endt or roll[i]:
            continue
        keep.append(i)
    return np.array(keep, np.int64)


def grid_date_of(S: pd.DataFrame, grid: pd.DatetimeIndex, pos: np.ndarray) -> np.ndarray:
    """The grid date each origin position belongs to (the last grid date <= the origin's session ... i.e. the one mapped)."""
    g = grid.values
    d = S.index.values[pos]
    j = np.searchsorted(g, d, side="left")
    j = np.clip(j, 0, len(g) - 1)
    return g[j]


def primary_rows(sid: str, S: pd.DataFrame, grid: pd.DatetimeIndex, end: str, level: str = "x_raw") -> pd.DataFrame:
    x = S[level].to_numpy(float)
    y = DA.target(S, C.H)
    ok = pairs_ok(S, x, y)
    cs = _cums(x, y, ok)
    pos = origin_positions(S, grid, end)
    rows = []
    gd = grid_date_of(S, grid, pos) if len(pos) else []
    for i, g in zip(pos, gd, strict=False):
        a, b, n, sdy, mu, sdx = ar_at(cs, i - C.H)
        if not (np.isfinite(a) and np.isfinite(x[i]) and np.isfinite(y[i]) and np.isfinite(S["beta"].iloc[i])):
            continue
        yh = a + b * x[i]
        rows.append({"sid": sid, "pos": int(i), "date": S.index[i], "gdate": pd.Timestamp(g), "y": y[i], "yhat": yh, "a": a, "b": b,
                     "n_train": n, "sd_y": sdy, "x": x[i]})
    return pd.DataFrame(rows)


def cw(y, yh) -> np.ndarray:
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    return y * y - (y - yh) ** 2 + yh * yh


def cw_pool(df: pd.DataFrame, yh_col: str = "yhat", seed: int = C.SEED, reps: int = C.N_BOOT, mean_block: float = 6.0) -> dict:
    """Pooled Clark-West test over (spread, grid date) rows; MSPE ratio with date-block bootstrap bounds."""
    if df is None or len(df) == 0:
        return {"n": 0, "verdict_pass": False, "decisive_p": None}
    d = df.copy()
    yh = d[yh_col].to_numpy(float)
    yh = np.where(np.isfinite(yh), yh, 0.0)
    d["f"] = cw(d["y"], yh)
    d["e2"] = (d["y"] - yh) ** 2
    d["y2"] = d["y"] ** 2
    by = d.groupby("gdate").agg(f=("f", "mean"), e2=("e2", "sum"), y2=("y2", "sum"), k=("f", "size")).sort_index()
    fm = by["f"].to_numpy()
    dk = C.nw_test(fm, small=True)
    cl = C.cluster_test(d["f"].to_numpy(), d["sid"].to_numpy())
    rng = np.random.default_rng(seed)
    nd = len(by)
    bm, br = np.empty(reps), np.empty(reps)
    E2, Y2 = by["e2"].to_numpy(), by["y2"].to_numpy()
    for r in range(reps):
        ix = C.stationary_index(nd, mean_block, rng) if nd > 1 else np.zeros(1, np.int64)
        bm[r] = fm[ix].mean()
        br[r] = E2[ix].sum() / Y2[ix].sum() if Y2[ix].sum() > 0 else np.nan
    bt = C.boot_p_le0(bm)
    ratio = float(d["e2"].sum() / d["y2"].sum()) if d["y2"].sum() > 0 else None
    rr = br[np.isfinite(br)]
    dec = C.pmax(dk.get("p"), cl.get("p"), bt.get("p_le_0"))
    mean_f = float(d["f"].mean())
    return {"n": int(len(d)), "n_dates": int(nd), "n_spreads": int(d["sid"].nunique()), "mean_f_pooled": mean_f, "mean_f_dates": float(fm.mean()),
            "t_dk": dk.get("t"), "p_dk": dk.get("p"), "dk": dk, "t_cluster": cl.get("t"), "p_cluster": cl.get("p"), "cluster": cl, "boot": bt,
            "decisive_p": dec, "analytic_p": dk.get("p"), "mspe_ratio": ratio,
            "mspe_ratio_lb95": float(np.percentile(rr, 5)) if len(rr) else None, "mspe_ratio_ub95": float(np.percentile(rr, 95)) if len(rr) else None,
            "verdict_pass": bool(mean_f > 0 and dec is not None and dec < C.LEVEL)}


def per_spread(df: pd.DataFrame, yh_col: str = "yhat") -> dict:
    out = {}
    for sid, g in df.groupby("sid"):
        yh = np.nan_to_num(g[yh_col].to_numpy(float))
        f = cw(g["y"], yh)
        tt = C.nw_test(f, lag=1, small=True)
        out[sid] = {"n": int(len(g)), "mean_f": float(f.mean()), "t_nw": tt.get("t"), "mspe_ratio": float(((g["y"] - yh) ** 2).sum() / (g["y"] ** 2).sum()),
                    "mean_b": float(g["b"].mean()) if "b" in g else None}
    return out


def breakeven(df: pd.DataFrame) -> dict:
    """Cost note: mean |yhat| / sd of the training 20-day change, the share of origins at >= 0.15 sd, and the pooled
    Mincer-Zarnowitz slope of y on yhat."""
    if len(df) == 0:
        return {}
    r = (df["yhat"].abs() / df["sd_y"]).to_numpy()
    yh, y = df["yhat"].to_numpy(), df["y"].to_numpy()
    v = np.var(yh)
    slope = float(np.cov(yh, y, bias=True)[0, 1] / v) if v > 0 else None
    return {"mean_abs_yhat_over_sd": float(np.nanmean(r)), "share_ge_bar": float(np.nanmean(r >= C.BREAK_EVEN_SIGMA)), "mz_slope": slope,
            "bar": C.BREAK_EVEN_SIGMA}


# ============================================================================ arms (same target, same origins)
def year_starts(dates: pd.DatetimeIndex) -> list[int]:
    return sorted(set(dates.year))


def arm_adj(sid, S, rows) -> np.ndarray:
    x = S["x_adj"].to_numpy(float)
    y = DA.target(S, C.H)
    cs = _cums(x, y, pairs_ok(S, x, y))
    out = np.full(len(rows), np.nan)
    for j, i in enumerate(rows["pos"].to_numpy()):
        a, b, *_ = ar_at(cs, i - C.H)
        out[j] = a + b * x[i] if np.isfinite(a) else np.nan
    return out


def _fit_index_before(S: pd.DataFrame, year: int) -> int:
    """Largest pair index s whose window ends before Jan 1 of `year` (s + H < first session of the year)."""
    first = np.searchsorted(S.index.values, np.datetime64(f"{year}-01-01"), side="left")
    return int(first - 1 - C.H)


def arm_tar(sid, S, rows) -> np.ndarray:
    x = S["x_raw"].to_numpy(float)
    y = DA.target(S, C.H)
    ok = pairs_ok(S, x, y)
    cs = _cums(x, y, ok)
    out = np.full(len(rows), np.nan)
    pos = rows["pos"].to_numpy()
    yrs = rows["date"].dt.year.to_numpy()
    for yr in sorted(set(yrs)):
        k = _fit_index_before(S, yr)
        a, b, n, sdy, mu, sdx = ar_at(cs, k)
        m = yrs == yr
        if not (np.isfinite(mu) and np.isfinite(sdx) and sdx > 0):
            out[m] = 0.0
            continue
        sel = ok.copy()
        sel[k + 1:] = False
        dev = x - mu
        sel &= np.abs(dev) > C.TAR_C * sdx
        if sel.sum() < 50:
            out[m] = 0.0
            continue
        A = np.column_stack([np.ones(sel.sum()), dev[sel]])
        coef, *_ = np.linalg.lstsq(A, y[sel], rcond=None)
        for j in np.flatnonzero(m):
            dv = x[pos[j]] - mu
            out[j] = 0.0 if abs(dv) < C.TAR_C * sdx else coef[0] + coef[1] * dv
    return out


def kalman_resid(xa: np.ndarray, xb: np.ndarray) -> np.ndarray:
    """One-step prediction errors of xa_t = alpha_t + beta_t xb_t with random-walk states (delta 1e-4, R 1e-3)."""
    n = len(xa)
    th = np.zeros(2)
    P = np.eye(2) * 10.0
    Q = np.eye(2) * C.KAL_DELTA / (1 - C.KAL_DELTA)
    e = np.full(n, np.nan)
    for t in range(n):
        if not (np.isfinite(xa[t]) and np.isfinite(xb[t])):
            continue
        P = P + Q
        Hh = np.array([1.0, xb[t]])
        e[t] = xa[t] - Hh @ th
        S_ = Hh @ P @ Hh + C.KAL_R
        K = P @ Hh / S_
        th = th + K * e[t]
        P = P - np.outer(K, Hh) @ P
    e[:250] = np.nan
    return e


def kalman_level(sid: str, S: pd.DataFrame, fr: dict) -> np.ndarray:
    s = next(x for x in DA.SPREADS if x[0] == sid)
    idx = S.index
    if s[2][0] == "ZM+ZL":
        xa = np.log(DA.CRUSH_W["ZM"] * fr["ZM"]["close"].reindex(idx) + DA.CRUSH_W["ZL"] * fr["ZL"]["close"].reindex(idx)).to_numpy()
        xb = np.log(fr["ZS"]["close"].reindex(idx) / 100.0).to_numpy()
    else:
        A, w = s[2]
        xa = np.log(w * fr[A]["close"].reindex(idx)).to_numpy()
        xb = np.log(fr[s[3]]["close"].reindex(idx)).to_numpy()
    return kalman_resid(xa, xb)


def arm_kalman(sid, S, rows, fr) -> np.ndarray:
    e = kalman_level(sid, S, fr)
    y = DA.target(S, C.H)
    cs = _cums(e, y, pairs_ok(S, e, y))
    out = np.full(len(rows), np.nan)
    for j, i in enumerate(rows["pos"].to_numpy()):
        a, b, *_ = ar_at(cs, i - C.H)
        out[j] = a + b * e[i] if np.isfinite(a) and np.isfinite(e[i]) else np.nan
    return out


def arm_msar(sid, S, rows) -> tuple[np.ndarray, dict]:
    """Two-regime Markov-switching regression (Hamilton; switching intercept, slope and variance) of the non-overlapping
    20-session change on the raw level, refit each January on pairs whose window ended before the year; forecast =
    sum_k P(regime k one grid step after the last fully observed pair) x (c_k + b_k x_t). Fit failure -> 0 (RW)."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    x = S["x_raw"].to_numpy(float)
    y = DA.target(S, C.H)
    ok = pairs_ok(S, x, y)
    q = np.arange(0, len(S), C.H)
    q = q[ok[q]]
    out = np.full(len(rows), np.nan)
    pos = rows["pos"].to_numpy()
    yrs = rows["date"].dt.year.to_numpy()
    info = {"fits": 0, "fail": 0}
    for yr in sorted(set(yrs)):
        m = np.flatnonzero(yrs == yr)
        k = _fit_index_before(S, yr)
        tr = q[q <= k]
        if len(tr) < 60:
            out[m] = 0.0
            info["fail"] += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = MarkovRegression(y[tr], k_regimes=2, exog=x[tr], switching_variance=True)
                res = mod.fit(disp=False)
                last = int(pos[m].max())
                qq = q[q + C.H <= last]
                mod2 = MarkovRegression(y[qq], k_regimes=2, exog=x[qq], switching_variance=True)
                r2 = mod2.filter(res.params)
                filt = np.asarray(r2.filtered_marginal_probabilities)
                Tm = np.asarray(mod2.regime_transition_matrix(res.params))[:, :, 0]
            pn = dict(zip(mod.param_names, np.asarray(res.params), strict=True))
            c = np.array([pn["const[0]"], pn["const[1]"]])
            bb = np.array([pn["x1[0]"], pn["x1[1]"]])
            info["fits"] += 1
            for j in m:
                J = int(np.searchsorted(qq + C.H, pos[j], side="right") - 1)
                if J < 0:
                    out[j] = 0.0
                    continue
                pred = Tm @ filt[J]
                out[j] = float(pred @ (c + bb * x[pos[j]]))
        except Exception:  # noqa: BLE001
            out[m] = 0.0
            info["fail"] += 1
    return out, info


# ---- PCA residual arm: Ward clusters (correlation distance) of the 46 V11 markets + YM, PC1 per cluster
def market_returns(v11_frames: dict, ym: pd.DataFrame | None) -> pd.DataFrame:
    cols = {c: np.log1p(f["r_cc"].astype(float).clip(lower=-0.95)) for c, f in v11_frames.items()}
    if ym is not None:
        cols["YM"] = np.log1p(ym["r_cc"].astype(float).clip(lower=-0.95))
    R = pd.DataFrame(cols).sort_index()
    return R


def clusters_at(R: pd.DataFrame, year: int) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    W = R[(R.index < pd.Timestamp(f"{year}-01-01")) & (R.index >= pd.Timestamp(C.TRAIN0))].iloc[-C.PCA_WIN:]
    keep = [c for c in W.columns if W[c].notna().mean() >= 0.7]
    if len(keep) < C.PCA_K + 2:
        return {}
    W = W[keep]
    corr = np.array(W.corr(min_periods=250).fillna(0.0).to_numpy(), dtype=float, copy=True)
    np.fill_diagonal(corr, 1.0)
    D = np.sqrt(np.clip(0.5 * (1 - corr), 0.0, None))
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="ward")
    lab = fcluster(Z, t=C.PCA_K, criterion="maxclust")
    mu, sd = W.mean(), W.std()
    out = {"members": {}, "weights": {}, "mu": mu, "sd": sd, "label": dict(zip(keep, lab.tolist(), strict=True)), "corr": corr, "keep": keep}
    Zs = ((W - mu) / sd).fillna(0.0)
    for c in sorted(set(lab.tolist())):
        mem = [k for k, l_ in zip(keep, lab, strict=True) if l_ == c]
        X = Zs[mem].to_numpy()
        if len(mem) == 1:
            w = np.array([1.0])
        else:
            ev, V = np.linalg.eigh(np.cov(X, rowvar=False))
            w = V[:, -1]
            w = w if w.sum() >= 0 else -w
        out["members"][c] = mem
        out["weights"][c] = w
    return out


def factor_index(R: pd.DataFrame, cl: dict, c: int) -> pd.Series:
    mem = cl["members"][c]
    Zs = ((R[mem] - cl["mu"][mem]) / cl["sd"][mem]).fillna(0.0)
    return pd.Series(Zs.to_numpy() @ cl["weights"][c], index=R.index).cumsum()


def collinearity(corr: np.ndarray) -> dict:
    ev = np.linalg.eigvalsh(corr)
    try:
        vif = np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        vif = np.full(len(corr), np.inf)
    return {"cond": float(ev.max() / max(ev.min(), 1e-12)), "vif_max": float(np.max(vif)), "vif_median": float(np.median(vif)), "k": int(len(corr))}


def arm_pca(sid, S, rows, R: pd.DataFrame, cl_by_year: dict) -> np.ndarray:
    legs = DA.legs_of(sid)
    y = DA.target(S, C.H)
    out = np.full(len(rows), np.nan)
    pos = rows["pos"].to_numpy()
    yrs = rows["date"].dt.year.to_numpy()
    dS = S["dS"].to_numpy(float)
    for yr in sorted(set(yrs)):
        m = np.flatnonzero(yrs == yr)
        cl = cl_by_year.get(yr) or {}
        cs_ = sorted({cl["label"][lg] for lg in legs if lg in cl.get("label", {})})
        if not cs_:
            out[m] = 0.0
            continue
        Fx = np.column_stack([factor_index(R, cl, c).reindex(S.index, method="ffill").diff().to_numpy() for c in cs_])
        w0 = max(R.index[R.index < pd.Timestamp(f"{yr}-01-01")][-C.PCA_WIN:][0], pd.Timestamp(C.TRAIN0))
        win = (S.index < pd.Timestamp(f"{yr}-01-01")) & (S.index >= w0)
        okw = win & np.isfinite(dS) & np.all(np.isfinite(Fx), axis=1)
        if okw.sum() < 250:
            out[m] = 0.0
            continue
        A = np.column_stack([np.ones(okw.sum()), Fx[okw]])
        g, *_ = np.linalg.lstsq(A, dS[okw], rcond=None)
        u = dS - np.nan_to_num(Fx) @ g[1:]
        u = np.where(np.isfinite(u), u, 0.0)
        xp = np.cumsum(u)
        k = _fit_index_before(S, yr)
        ok = pairs_ok(S, xp, y)
        ok[k + 1:] = False
        cs = _cums(xp, y, ok)
        a, b, *_ = ar_at(cs, len(S) - 1)
        for j in m:
            out[j] = a + b * xp[pos[j]] if np.isfinite(a) else 0.0
    return out


# ============================================================================ assumption table (reported, never used to select)
def qlr_break(x: np.ndarray, trim: float = 0.15, step: int = 5) -> dict:
    """Andrews sup-F for one break in (a, b) of dx_t = a + b x_{t-1} + e."""
    x = x[np.isfinite(x)]
    dx, xl = np.diff(x), x[:-1]
    n = len(dx)
    if n < 200:
        return {"supF": None, "at": None}
    A = np.column_stack([np.ones(n), xl])

    def ssr(Ai, yi):
        c, *_ = np.linalg.lstsq(Ai, yi, rcond=None)
        r = yi - Ai @ c
        return float(r @ r)

    s0 = ssr(A, dx)
    best, at = -np.inf, None
    for k in range(int(trim * n), int((1 - trim) * n), step):
        s1 = ssr(A[:k], dx[:k]) + ssr(A[k:], dx[k:])
        F = ((s0 - s1) / 2) / (s1 / (n - 4))
        if F > best:
            best, at = F, k
    return {"supF": float(best), "at_index": at, "cv5_andrews_q2": 11.79}


def assumption_table(sid: str, S: pd.DataFrame) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.tsa.stattools import adfuller, kpss

    m = (S.index >= pd.Timestamp(C.IS0)) & (S.index <= pd.Timestamp(C.IS1))
    x = S.loc[m, "x_raw"].to_numpy(float)
    x = x[np.isfinite(x)]
    d = S.loc[m, "dS"].to_numpy(float)
    d = d[np.isfinite(d)]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["adf_p"] = float(adfuller(x, autolag="AIC", regression="c")[1])
        except Exception:  # noqa: BLE001
            out["adf_p"] = None
        try:
            out["kpss_p"] = float(kpss(x, regression="c", nlags="auto")[1])
        except Exception:  # noqa: BLE001
            out["kpss_p"] = None
        try:
            out["ljungbox10_p"] = float(acorr_ljungbox(d, lags=[10], return_df=True)["lb_pvalue"].iloc[0])
        except Exception:  # noqa: BLE001
            out["ljungbox10_p"] = None
        try:
            out["arch_lm5_p"] = float(het_arch(d - d.mean(), nlags=5)[1])
        except Exception:  # noqa: BLE001
            out["arch_lm5_p"] = None
    q = qlr_break(x)
    idx = S.index[m][np.isfinite(S.loc[m, "x_raw"].to_numpy(float))]
    out["qlr_supF"] = q["supF"]
    out["qlr_break_date"] = str(idx[q["at_index"] + 1].date()) if q.get("at_index") is not None else None
    out["stationary_by_adf_kpss"] = bool(out.get("adf_p") is not None and out["adf_p"] < 0.05 and out.get("kpss_p") is not None and out["kpss_p"] > 0.05)
    return out


# ============================================================================ MON-FUTRV: z-band spread book
def mon_spread(sid: str, S: pd.DataFrame, fr: dict, uni: dict, start: str = C.IS0) -> pd.DataFrame:
    """Daily gross P&L and cost (NAV fractions, NAV = 1, fractional contracts) of one spread's z-band trades.
    z_t = (x_t - mu_t) / sd_t from the expanding AR of the 20-session change on the raw level (b_t < 0 required);
    enter at |z| >= 2 (short the spread when z >= 2), exit when z crosses 0, stop at |z| >= 4 (then locked until z crosses
    0). Decisions at close t are filled at close t + 1. Size fixed at the fill: TAU / sd_60(dS) of spread risk, legs by
    value weight (CRUSH numerator) and beta_t (curve spreads). Costs: 1 tick + USD 2.50 per contract side on every leg at
    entry and exit, and on both sides of each leg's roll while held (trendsr rollcost days)."""
    s = next(x for x in DA.SPREADS if x[0] == sid)
    legs = DA.legs_of(sid)
    idx = S.index
    n = len(idx)
    x = S["x_raw"].to_numpy(float)
    y = DA.target(S, C.H)
    cs = _cums(x, y, pairs_ok(S, x, y))
    sd = pd.Series(S["dS"].to_numpy(float)).rolling(C.SIG_WIN, min_periods=C.SIG_MIN).std().to_numpy()
    beta = S["beta"].to_numpy(float)
    px = {lg: fr[lg]["close"].astype(float).reindex(idx).to_numpy() for lg in legs}
    dP = {lg: fr[lg]["adj"].astype(float).reindex(idx).diff().to_numpy() for lg in legs}
    rc = {}
    for lg in legs:
        cnt = fr[lg]["rollcost"].astype(int).cumsum().reindex(idx, method="ffill").fillna(0).to_numpy()
        rc[lg] = np.r_[0, np.diff(cnt)] > 0
    mult = {lg: float(uni[lg][4]) for lg in legs}
    cside = {lg: float(uni[lg][5]) * mult[lg] + 2.50 for lg in legs}
    z = np.full(n, np.nan)
    for i in range(n):
        a, b, nn, sdy, mu, sdx = ar_at(cs, i - C.H)
        if np.isfinite(mu) and np.isfinite(sdx) and sdx > 0 and np.isfinite(x[i]):
            z[i] = (x[i] - mu) / sdx
    gross, cost, posv = np.zeros(n), np.zeros(n), np.zeros(n)
    state, lock = 0, 0           # desired position decided at close; lock = sign of the stopped side until z crosses 0
    held, nl = 0, {}
    t0 = int(np.searchsorted(idx.values, np.datetime64(start)))
    pending = None
    for i in range(n):
        # 1) P&L of the position held into session i
        if held != 0:
            gross[i] = sum(nl[lg] * dP[lg][i] * mult[lg] for lg in legs if np.isfinite(dP[lg][i]))
            cost[i] += sum(2 * abs(nl[lg]) * cside[lg] for lg in legs if rc[lg][i])
        # 2) fill the decision made at close i - 1 at close i
        if pending is not None:
            want, size = pending
            if want != held:
                if held != 0:
                    cost[i] += sum(abs(nl[lg]) * cside[lg] for lg in legs)
                    held, nl = 0, {}
                if want != 0 and np.isfinite(size):
                    nl = _contracts(s, legs, want, size, px, beta, mult, i)
                    if nl is not None:
                        cost[i] += sum(abs(nl[lg]) * cside[lg] for lg in legs)
                        held = want
                    else:
                        nl = {}
            pending = None
        posv[i] = held
        # 3) decision at close i
        if i < t0:
            continue
        zi = z[i]
        if not np.isfinite(zi):
            state = 0
        else:
            if lock != 0 and np.sign(zi) != lock:
                lock = 0
            if state == 1 and (zi >= C.ZOUT or zi <= -C.ZSTOP):
                if zi <= -C.ZSTOP:
                    lock = -1
                state = 0
            elif state == -1 and (zi <= C.ZOUT or zi >= C.ZSTOP):
                if zi >= C.ZSTOP:
                    lock = 1
                state = 0
            if state == 0 and lock == 0:
                if C.ZIN <= zi < C.ZSTOP:
                    state = -1
                elif -C.ZSTOP < zi <= -C.ZIN:
                    state = 1
        if state != held:
            pending = (state, C.TAU / sd[i] if np.isfinite(sd[i]) and sd[i] > 0 else np.nan)
    return pd.DataFrame({"gross": gross, "cost": cost, "pos": posv, "z": z}, index=idx)


def _contracts(s, legs, sign, units, px, beta, mult, i):
    if s[2][0] == "ZM+ZL":
        N = DA.CRUSH_W["ZM"] * px["ZM"][i] + DA.CRUSH_W["ZL"] * px["ZL"][i]
        w = {"ZM": DA.CRUSH_W["ZM"] * px["ZM"][i] / N, "ZL": DA.CRUSH_W["ZL"] * px["ZL"][i] / N}
        num = {"ZM": units * w["ZM"], "ZL": units * w["ZL"]}
        den = (s[3], units * 1.0)
    else:
        num = {s[2][0]: units}
        den = (s[3], units * (beta[i] if np.isfinite(beta[i]) else np.nan))
    out = {}
    for lg, v in num.items():
        if not (np.isfinite(px[lg][i]) and px[lg][i] > 0):
            return None
        out[lg] = sign * v / (px[lg][i] * mult[lg])
    lg, v = den
    if not (np.isfinite(v) and np.isfinite(px[lg][i]) and px[lg][i] > 0):
        return None
    out[lg] = -sign * v / (px[lg][i] * mult[lg])
    return out
