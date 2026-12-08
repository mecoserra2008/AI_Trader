"""TSX spread statistics: aligned panel, log spread, hedge ratios, OU half-life, cointegration, breaks, break detector.

House rule: every spread is log(P_SPCX / P_TSLA) (or its hedge-ratio version log P_SPCX - a - b log P_TSLA); simple returns
appear only in labelled dollar P&L. All rolling quantities use data up to and including bar t (known at its close).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.research.tsx import data as D

NY = "America/New_York"
US_HOLIDAYS = {pd.Timestamp(x).date() for x in ("2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15",
                                                  "2027-03-26", "2027-05-31")}


# ------------------------------------------------------------------------------------------------------------ panel
def trading_days() -> set:
    """US cash trading days from the yfinance daily bars (union of SPCX and TSLA); weekdays as a fallback."""
    days: set = set()
    for tk in D.CASH:
        c = D.cash(tk, "1d")
        if len(c):
            days |= set(c.index.tz_convert(NY).date)
    if days:
        # after the last printed daily bar: weekdays minus the scheduled NYSE / Nasdaq full-day holidays (the calendar is
        # known in advance, so this is not look-ahead)
        last = max(days)
        for d in pd.date_range(pd.Timestamp(last) + pd.Timedelta("1D"), periods=120, freq="D"):
            if d.dayofweek < 5 and d.date() not in US_HOLIDAYS:
                days.add(d.date())
    return days


def session_mask(idx: pd.DatetimeIndex, tf_min: int, days: set | None = None) -> np.ndarray:
    """True for bars that open inside the US regular session (09:30 <= open, open + tf <= 16:00 New York) on a trading day."""
    et = idx.tz_convert(NY)
    m = et.hour * 60 + et.minute
    ok = (m >= 570) & (m + tf_min <= 960)
    if days:
        ok &= np.isin(np.array(et.date, dtype=object), np.array(sorted(days), dtype=object))
    else:
        ok &= et.day_of_week < 5
    return np.asarray(ok)


def panel(tf: str = "5m", start: str | None = None, end: str | None = None, with_index: bool = True) -> pd.DataFrame:
    """Bar-aligned panel (bar open time index, closes forward-filled through missing bars).

    columns: s_c, t_c (SPCX / TSLA perp last close), s_o, t_o (opens), lnls, lnlt (log closes), spread = lnls - lnlt,
    s_ix, t_ix (Bybit index closes), q_c (QQQ perp close, 5m only), fund_s, fund_t (funding rate settled at this bar's close),
    session (US regular session bar), day (New York date)."""
    step = pd.Timedelta(minutes=D.TF_MIN[tf])
    s, t = D.perp("SPCX", tf), D.perp("TSLA", tf)
    lo = max(s.index.min(), t.index.min())
    hi = min(s.index.max(), t.index.max())
    if start:
        lo = max(lo, pd.Timestamp(start, tz="UTC"))
    if end:
        hi = min(hi, pd.Timestamp(end, tz="UTC") - step)
    idx = pd.date_range(lo, hi, freq=step, tz="UTC")
    out = pd.DataFrame(index=idx)
    for k, f in (("s", s), ("t", t)):
        f = f.reindex(idx)
        out[f"{k}_c"] = f.close.ffill()
        out[f"{k}_o"] = f.open.fillna(out[f"{k}_c"].shift(1)).fillna(out[f"{k}_c"])
        out[f"{k}_v"] = f.turnover.fillna(0.0)
    if with_index:
        for k, sym in (("s", "SPCX"), ("t", "TSLA")):
            try:
                ix = D.perp(sym, tf, "index").reindex(idx)
                out[f"{k}_ix"] = ix.close.ffill()
            except FileNotFoundError:
                out[f"{k}_ix"] = np.nan
    if tf == "5m":
        try:
            q = D.perp("QQQ", "5m").reindex(idx)
            out["q_c"] = q.close.ffill()
        except FileNotFoundError:
            out["q_c"] = np.nan
    out["lnls"], out["lnlt"] = np.log(out.s_c), np.log(out.t_c)
    out["spread"] = out.lnls - out.lnlt
    for k, sym in (("s", "SPCX"), ("t", "TSLA")):
        out[f"fund_{k}"] = 0.0
        f = D.funding_rates(sym)
        pos = idx.get_indexer(f.event_ts - step)  # settlement at ts = close of the bar opening at ts - step
        ok = pos >= 0
        vals = out[f"fund_{k}"].to_numpy().copy()
        np.add.at(vals, pos[ok], f.rate.to_numpy()[ok])
        out[f"fund_{k}"] = vals
    days = trading_days()
    out["session"] = session_mask(idx, D.TF_MIN[tf], days)
    out["day"] = np.array(idx.tz_convert(NY).date)
    return out


# ------------------------------------------------------------------------------------------------------------ hedge
def rolling_ols(y: np.ndarray, x: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling OLS y = a + b x over the trailing w rows (inclusive). Returns (a, b); NaN before w rows."""
    ys, xs = pd.Series(y), pd.Series(x)
    mx, my = xs.rolling(w).mean(), ys.rolling(w).mean()
    cov = (xs * ys).rolling(w).mean() - mx * my
    var = (xs * xs).rolling(w).mean() - mx * mx
    b = cov / var.where(var > 0)
    a = my - b * mx
    return a.to_numpy(), b.to_numpy()


@dataclass
class KalmanOut:
    a: np.ndarray
    b: np.ndarray
    e: np.ndarray     # one-step-ahead forecast error y_t - (a_{t|t-1} + b_{t|t-1} x_t)
    q: np.ndarray     # its predicted variance


def kalman_beta(y: np.ndarray, x: np.ndarray, delta: float = 1e-5, r: float | None = None, warm: int = 100) -> KalmanOut:
    """Random-walk state (a, b) regression y_t = a_t + b_t x_t + v_t, v ~ N(0, r); state noise W = delta / (1 - delta) I
    (Chan 2013 parametrisation). r defaults to the OLS residual variance over the first `warm` rows. Causal: the error and
    variance at t use the state estimated from rows < t."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    if r is None:
        Z = X[:warm]
        bb = np.linalg.lstsq(Z, y[:warm], rcond=None)[0]
        r = float(np.var(y[:warm] - Z @ bb)) or 1e-6
        theta = bb.copy()
    else:
        theta = np.linalg.lstsq(X[:warm], y[:warm], rcond=None)[0]
    P = np.eye(2) * 1.0
    W = delta / (1 - delta) * np.eye(2)
    A, B, E, Q = (np.full(n, np.nan) for _ in range(4))
    for i in range(n):
        if not (np.isfinite(y[i]) and np.isfinite(x[i])):
            continue
        P = P + W
        h = X[i]
        yhat = h @ theta
        q = float(h @ P @ h + r)
        e = y[i] - yhat
        E[i], Q[i] = e, q
        K = P @ h / q
        theta = theta + K * e
        P = P - np.outer(K, h) @ P
        A[i], B[i] = theta
    return KalmanOut(A, B, E, Q)


# ------------------------------------------------------------------------------------------------------------ OU / coint
def ou_half_life(s: np.ndarray) -> dict:
    """AR(1) on the level: s_t = c + phi s_{t-1} + e; half-life = -ln 2 / ln phi (bars); kappa = -ln phi per bar."""
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    if len(s) < 30:
        return {"n": len(s), "phi": float("nan"), "half_life": float("nan")}
    a, b = s[:-1], s[1:]
    X = np.column_stack([np.ones(len(a)), a])
    c, phi = np.linalg.lstsq(X, b, rcond=None)[0]
    res = b - X @ np.array([c, phi])
    hl = -math.log(2) / math.log(phi) if 0 < phi < 1 else (float("inf") if phi >= 1 else 0.5)
    mu = c / (1 - phi) if phi != 1 else float("nan")
    return {"n": int(len(s)), "phi": float(phi), "half_life": float(hl), "mu": float(mu), "sigma_eps": float(res.std(ddof=2))}


def engle_granger(y: np.ndarray, x: np.ndarray) -> dict:
    from statsmodels.tsa.stattools import coint

    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 50:
        return {"n": int(ok.sum()), "p": float("nan")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, p, _ = coint(y[ok], x[ok], autolag="AIC")
    b = np.polyfit(x[ok], y[ok], 1)
    return {"n": int(ok.sum()), "t": float(t), "p": float(p), "beta": float(b[0]), "alpha": float(b[1])}


def johansen(Y: np.ndarray, k_ar_diff: int = 1) -> dict:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    Y = Y[np.all(np.isfinite(Y), axis=1)]
    if len(Y) < 50:
        return {"n": len(Y)}
    r = coint_johansen(Y, det_order=0, k_ar_diff=k_ar_diff)
    return {"n": int(len(Y)), "trace": [float(v) for v in r.lr1], "trace_crit95": [float(v) for v in r.cvt[:, 1]],
            "maxeig": [float(v) for v in r.lr2], "maxeig_crit95": [float(v) for v in r.cvm[:, 1]],
            "rank_trace_95": int(sum(r.lr1[i] > r.cvt[i, 1] for i in range(len(r.lr1)) if all(r.lr1[j] > r.cvt[j, 1] for j in range(i + 1)))),
            "evec0": [float(v) for v in r.evec[:, 0]]}


def rolling_coint_p(y: np.ndarray, x: np.ndarray, ends: np.ndarray, w: int) -> np.ndarray:
    """Engle-Granger p-value on rows [end - w + 1, end] for each end index (causal at the end row)."""
    out = np.full(len(ends), np.nan)
    for i, e in enumerate(ends):
        lo = e - w + 1
        if lo < 0:
            continue
        out[i] = engle_granger(y[lo:e + 1], x[lo:e + 1]).get("p", np.nan)
    return out


def rolling_adf_t(s: np.ndarray, ends: np.ndarray, w: int) -> np.ndarray:
    """ADF t-stat (constant, 1 lagged difference) of s on rows [end - w + 1, end]."""
    out = np.full(len(ends), np.nan)
    for i, e in enumerate(ends):
        lo = e - w + 1
        if lo < 0:
            continue
        x = s[lo:e + 1]
        x = x[np.isfinite(x)]
        if len(x) < 30:
            continue
        d = np.diff(x)
        yv, x1, x2 = d[1:], x[1:-1], d[:-1]
        X = np.column_stack([np.ones(len(yv)), x1, x2])
        b, *_ = np.linalg.lstsq(X, yv, rcond=None)
        res = yv - X @ b
        s2 = res @ res / (len(yv) - 3)
        cov = s2 * np.linalg.pinv(X.T @ X)
        out[i] = b[1] / math.sqrt(cov[1, 1]) if cov[1, 1] > 0 else np.nan
    return out


# ------------------------------------------------------------------------------------------------------------ breaks
def chow(y: np.ndarray, X: np.ndarray, k: int, hac_lag: int | None = None) -> dict:
    """Chow F test of a break at row k (all coefficients). With hac_lag, a Wald test of the interaction terms with a
    Newey-West covariance is reported as well (robust to heteroskedasticity and autocorrelation)."""
    from scipy import stats

    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    pos = np.cumsum(ok) - 1
    y, X = y[ok], X[ok]
    kk = int(pos[min(k, len(pos) - 1)]) + 1 if k > 0 else 0
    n, q = X.shape
    if kk < q + 5 or n - kk < q + 5:
        return {"skip": "segment too short", "n": n, "k": kk}

    def ssr(yy, XX):
        b = np.linalg.lstsq(XX, yy, rcond=None)[0]
        e = yy - XX @ b
        return float(e @ e), b

    s0, _ = ssr(y, X)
    s1, b1 = ssr(y[:kk], X[:kk])
    s2, b2 = ssr(y[kk:], X[kk:])
    F = ((s0 - s1 - s2) / q) / ((s1 + s2) / (n - 2 * q))
    out = {"n": n, "k": kk, "F": float(F), "p": float(1 - stats.f.cdf(F, q, n - 2 * q)), "b_before": b1.tolist(), "b_after": b2.tolist()}
    if hac_lag is not None:
        import statsmodels.api as sm

        dmy = (np.arange(n) >= kk).astype(float)[:, None]
        Z = np.column_stack([X, X * dmy])
        r = sm.OLS(y, Z).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lag})
        Rm = np.zeros((q, 2 * q))
        Rm[:, q:] = np.eye(q)
        w = r.wald_test(Rm, scalar=True)
        out.update(wald_hac=float(w.statistic), p_hac=float(w.pvalue))
    return out


def cusum_alarm(z: np.ndarray, k: float = 0.5, h: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Page CUSUM on standardised innovations z (NaN skipped). Returns (alarm flag per row, statistic max(S+, S-)).
    The statistic resets to 0 after an alarm."""
    sp = sm_ = 0.0
    alarm = np.zeros(len(z), bool)
    stat = np.zeros(len(z))
    for i, v in enumerate(z):
        if not np.isfinite(v):
            stat[i] = max(sp, sm_)
            continue
        sp = max(0.0, sp + v - k)
        sm_ = max(0.0, sm_ - v - k)
        stat[i] = max(sp, sm_)
        if stat[i] > h:
            alarm[i] = True
            sp = sm_ = 0.0
    return alarm, stat


def mean_shift_bp(y: np.ndarray, dates: list, max_breaks: int = 3) -> dict:
    """Bai-Perron (econ_gate implementation) on a level series with a constant only: mean-shift dates."""
    from ai_trader.research.econ_gate import bai_perron

    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y = y[ok]
    ds = [d for d, o in zip(dates, ok, strict=True) if o]
    r = bai_perron(y, np.ones((len(y), 1)), max_breaks=max_breaks)
    for m, v in r.get("m", {}).items():
        v["break_dates"] = [str(ds[min(b, len(ds) - 1)]) for b in v["breaks"]]
    return r


def calibrate_r(y: np.ndarray, x: np.ndarray, delta: float, grid: np.ndarray | None = None, burn: int = 100) -> dict:
    """Observation-noise variance r of the Kalman hedge by Gaussian maximum likelihood of the one-step forecast errors
    (prediction-error decomposition) over a log grid, for a fixed delta. Fit on design data only; frozen afterwards."""
    grid = np.logspace(-7, -2, 26) if grid is None else grid
    best = None
    out = []
    for r in grid:
        k = kalman_beta(y, x, delta=delta, r=float(r))
        e, q = k.e[burn:], k.q[burn:]
        ok = np.isfinite(e) & np.isfinite(q) & (q > 0)
        nll = 0.5 * float(np.sum(np.log(q[ok]) + e[ok] ** 2 / q[ok]))
        out.append((float(r), nll))
        if best is None or nll < best[1]:
            best = (float(r), nll)
    zz = kalman_beta(y, x, delta=delta, r=best[0])
    z = zz.e[burn:] / np.sqrt(zz.q[burn:])
    return {"delta": delta, "r": best[0], "nll": best[1], "z_sd": float(np.nanstd(z)), "z_abs_gt2": float(np.nanmean(np.abs(z) > 2))}
