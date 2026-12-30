"""OSA-FUTVOL-RANGE: log-HAR on a range-based daily variance (Garman-Klass with the overnight gap) vs a close-to-close
log-HAR and the V11 engine's vol estimate, forecasting next-h-session close-to-close variance (QLIKE), on the markets that
pass D-FUT-OHLC.

Per market, refit each January on sessions from TRAIN0 (2002-03-01) whose target window ended before the year (expanding;
>= 750 rows):
  ln max(RV_h, fl_RV) = c + b_d ln v_t + b_w ln mean(v_{t-4..t}) + b_m ln mean(v_{t-21..t}) + e,
  v = max(proxy, fl_v), RV_h = sum_{s=t+1..t+h} r_s^2 (r = roll-cleaned log close-to-close return); floors fl = the 1st
  percentile of the training sample's positive values; forecast = exp(fit) x the Duan smearing factor, floored at fl_RV.
V11 forecast: h x (daily_vol_abs / close)^2 (trendsr engine.instrument_signals). QLIKE(f, RV) = RV/f - ln(RV/f) - 1 with
RV floored at fl_RV. Gain(A vs B) = 1 - sum QLIKE_A / sum QLIKE_B (pooled market-days). Test (gain_test): decisive p =
max(market-cluster CR1 t of d = QLIKE_B - QLIKE_A (G - 1 df), NW t on the per-date cross-market mean d (lag max(NW, h);
analytic companion), market-bootstrap P*(gain <= 0)); a comparison passes iff gain >= 0.02 and decisive p < 0.05.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C
from . import data as DA

PROXIES = ("CC", "GK", "PK", "RS")


def har_x(v: np.ndarray, fl: float) -> np.ndarray:
    v = np.maximum(v, fl)
    s = pd.Series(v)
    w = s.rolling(5, min_periods=5).mean().to_numpy()
    m = s.rolling(22, min_periods=22).mean().to_numpy()
    return np.column_stack([np.ones(len(v)), np.log(v), np.log(w), np.log(m)])


def rv_target(r: np.ndarray, h: int) -> np.ndarray:
    n = len(r)
    r2 = r * r
    ok = np.isfinite(r2)
    cs = np.r_[0.0, np.cumsum(np.where(ok, r2, 0.0))]
    cn = np.r_[0, np.cumsum(ok)]
    out = np.full(n, np.nan)
    if n > h:
        s = cs[h + 1:] - cs[1:-h]
        c = cn[h + 1:] - cn[1:-h]
        out[:n - h] = np.where(c == h, s, np.nan)
    return out


def qlike(f: np.ndarray, rv: np.ndarray) -> np.ndarray:
    x = rv / f
    return x - np.log(x) - 1.0


def market_forecasts(code: str, h: int, proxies=PROXIES, source: str = "frozen", F: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows (one per origin session with a full target window and every forecast available): date, RV (floored), QLIKE per
    model (HAR on each proxy, V11)."""
    F = DA.ohlc_frame(code, source) if F is None else F
    P = DA.range_proxies(F)
    r = F["r"].to_numpy(float)
    rv = rv_target(r, h)
    idx = F.index
    n = len(idx)
    yrs = idx.year.to_numpy()
    end_pos = np.arange(n) + h
    fc = {p: np.full(n, np.nan) for p in proxies}
    flr = np.full(n, np.nan)
    first_year = idx[min(C.VOL_MIN_TRAIN + h + 22, n - 1)].year
    for yr in range(first_year, idx[-1].year + 1):
        m = yrs == yr
        if not m.any():
            continue
        first = int(np.flatnonzero(m)[0])
        tr = (np.arange(n) >= 22) & (idx >= pd.Timestamp(C.TRAIN0)) & (end_pos < first) & np.isfinite(rv) & (rv > 0)
        if tr.sum() < C.VOL_MIN_TRAIN:
            continue
        fl_rv = float(np.percentile(rv[tr], 1))
        flr[m] = fl_rv
        ytr = np.log(np.maximum(rv[tr], fl_rv))
        for p in proxies:
            v = P[p]
            t0 = int(np.searchsorted(idx.values, np.datetime64(C.TRAIN0)))
            pos_v = v[t0:first][np.isfinite(v[t0:first]) & (v[t0:first] > 0)]
            if len(pos_v) < 100:
                continue
            fl_v = float(np.percentile(pos_v, 1))
            X = har_x(np.where(np.isfinite(v), v, fl_v), fl_v)
            ok = tr & np.all(np.isfinite(X), axis=1)
            if ok.sum() < C.VOL_MIN_TRAIN:
                continue
            coef, *_ = np.linalg.lstsq(X[ok], np.log(np.maximum(rv[ok], fl_rv)), rcond=None)
            res = np.log(np.maximum(rv[ok], fl_rv)) - X[ok] @ coef
            smear = float(np.mean(np.exp(res)))
            fc[p][m] = np.maximum(np.exp(X[m] @ coef) * smear, fl_rv)
        del ytr
    v11 = np.maximum(h * F["v11_sd"].to_numpy(float) ** 2, np.where(np.isfinite(flr), flr, 0.0))
    rvf = np.maximum(rv, flr)
    endd = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    endd[:n - h] = idx.values[h:]
    out = pd.DataFrame({"date": idx, "end": endd, "RV": rvf}, index=idx)
    for p in proxies:
        out[f"q_{p}"] = qlike(fc[p], rvf)
    out["q_V11"] = qlike(np.where(v11 > 0, v11, np.nan), rvf)
    keep = np.isfinite(out[[f"q_{p}" for p in proxies] + ["q_V11"]].to_numpy()).all(axis=1) & ~np.isnat(endd)
    out = out[keep]
    out["code"] = code
    return out.reset_index(drop=True)


def segment(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    return df[(df["date"] >= pd.Timestamp(lo)) & (df["end"] <= pd.Timestamp(hi))]


def gain_test(df: pd.DataFrame, a: str, b: str, h: int, reps: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """A beats B: gain = 1 - sum q_A / sum q_B."""
    if len(df) == 0:
        return {"n": 0, "pass": False}
    qa, qb = df[f"q_{a}"].to_numpy(), df[f"q_{b}"].to_numpy()
    gain = 1.0 - qa.sum() / qb.sum()
    d = qb - qa
    cl = C.cluster_test(d, df["code"].to_numpy())
    dm = pd.Series(d).groupby(df["date"].to_numpy()).mean().sort_index().to_numpy()
    nw = C.nw_test(dm, lag=max(C.nw_lag(len(dm)), h), small=True)
    codes = df["code"].to_numpy()
    lev = np.unique(codes)
    sa = pd.Series(qa).groupby(codes).sum().reindex(lev).to_numpy()
    sb = pd.Series(qb).groupby(codes).sum().reindex(lev).to_numpy()
    rng = np.random.default_rng(seed)
    bg = np.empty(reps)
    for r in range(reps):
        ix = rng.integers(0, len(lev), len(lev))
        bg[r] = 1.0 - sa[ix].sum() / sb[ix].sum()
    bt = C.boot_p_le0(bg)
    dec = C.pmax(cl.get("p"), nw.get("p"), bt.get("p_le_0"))
    ub_cl = cl.get("ub95")
    return {"n": int(len(df)), "markets": int(len(lev)), "days": int(len(dm)), "gain": float(gain), "mean_d": float(d.mean()), "cluster": cl, "nw_dates": nw,
            "boot_gain": bt, "decisive_p": dec, "analytic_p": nw.get("p"),
            "pass": bool(gain >= C.GAIN_BAR and dec is not None and dec < C.LEVEL),
            "contra": bool(bt.get("p95") is not None and bt["p95"] < 0 and ub_cl is not None and ub_cl < 0)}


def per_market_gain(df: pd.DataFrame, a: str, b: str) -> dict:
    return {c: float(1 - g[f"q_{a}"].sum() / g[f"q_{b}"].sum()) for c, g in df.groupby("code")}
