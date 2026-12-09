"""SPRGB core: stationarity battery, WTI-Brent constructions, GARCH / rolling-sd bands, the band harness.

Registered in research/hypotheses_pending/SPRGB.yaml (H-SG-1..4) before any number was computed.

Two different "differences of logs":
  s(t)  = log P_A(t) - log P_B(t)  the LEVEL of the log spread. A band anchored on a past mean only reverts if s is stationary.
  ds(t) = s(t) - s(t-1)            the spread's log return. Almost always stationary; that says nothing about mean reversion.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.spreads2 import core as S2

CUT = pd.Timestamp("2026-07-01")
K_GRID = (1.5, 2.0, 2.5)
PHI_CAP = 0.995
# futures-like all-in bp per leg per fill (TT, MT, MM, VIP, REB) for the cash WTI-Brent legs: CL / BZ tick 0.01 on ~$70
# (half-spread ~0.7 bp) + ~0.3-0.5 bp fees; maker levels assume the passive order fills.
FUT_LEVELS = {"TT": (1.5, 1.5), "MT": (1.25, 1.25), "MM": (1.0, 1.0), "VIP": (0.5, 0.5), "REB": (0.0, 0.0)}


# ====================================================================== stationarity battery
def half_life(x: np.ndarray) -> dict:
    """OU half-life (bars) from dx = a + b x(-1) + e, HAC (Bartlett, auto lag) 95 % CI. inf when b >= 0."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return {"b": float("nan"), "hl": float("nan"), "lo": float("nan"), "hi": float("nan")}
    dx, xl = np.diff(x), x[:-1]
    X = np.column_stack([np.ones(len(xl)), xl])
    o = G.ols(dx, X)
    V = G.hac_cov(X, o["resid"], o["XtX_inv"], G.nw_auto_lag(len(dx)))
    b, se = float(o["beta"][1]), math.sqrt(max(V[1, 1], 0.0))

    def hl(bb: float) -> float:
        return float(math.log(0.5) / math.log(1 + bb)) if -1 < bb < 0 else (0.0 if bb <= -1 else float("inf"))
    return {"b": b, "se": se, "hl": hl(b), "lo": hl(b - 1.96 * se), "hi": hl(b + 1.96 * se), "bounded": bool(b + 1.96 * se < 0)}


def battery(x: np.ndarray, q: int = 5, za: bool = True) -> dict:
    """ADF + KPSS (econ_gate), Phillips-Perron, Lo-MacKinlay variance ratio (robust), Zivot-Andrews, OU half-life."""
    from arch.unitroot import PhillipsPerron, VarianceRatio, ZivotAndrews

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    out: dict = {"n": int(len(x))}
    if len(x) < 40 or np.std(x) == 0:
        out["verdict"] = "insufficient"
        return out
    ak = G.adf_kpss(x)
    out.update({k: ak.get(k) for k in ("adf_p", "kpss_p", "verdict")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["pp_p"] = float(PhillipsPerron(x, trend="c").pvalue)
        except Exception as e:  # noqa: BLE001
            out["pp_err"] = str(e)[:80]
        try:
            vr = VarianceRatio(x, lags=q, trend="c", robust=True)
            out["vr"], out["vr_p"] = float(vr.vr), float(vr.pvalue)
        except Exception as e:  # noqa: BLE001
            out["vr_err"] = str(e)[:80]
        if za:
            try:
                z = ZivotAndrews(x, lags=min(4, len(x) // 20), trend="c", trim=0.15)
                out["za_p"] = float(z.pvalue)
            except Exception as e:  # noqa: BLE001
                out["za_err"] = str(e)[:80]
    out["hl"] = half_life(x)
    return out


def rolling_share(x: np.ndarray, win: int, step: int) -> dict:
    """ADF / KPSS verdicts and half-lives on rolling windows."""
    v, hls = [], []
    for a in range(0, len(x) - win + 1, step):
        w = x[a:a + win]
        w = w[np.isfinite(w)]
        if len(w) < win // 2:
            continue
        v.append(G.adf_kpss(w).get("verdict"))
        hls.append(half_life(w)["hl"])
    v = np.array(v)
    return {"windows": int(len(v)), "share_stationary": float(np.mean(v == "stationary")) if len(v) else float("nan"),
            "share_unit_root": float(np.mean(v == "unit_root")) if len(v) else float("nan"),
            "median_hl": float(np.median(hls)) if hls else float("nan")}


# ====================================================================== WTI-Brent cash constructions
def _us_bdays(start: str, end: str) -> pd.DatetimeIndex:
    from pandas.tseries.holiday import USFederalHolidayCalendar

    hol = USFederalHolidayCalendar().holidays(start, end)
    return pd.bdate_range(start, end, freq="C", holidays=hol)


def wti_expiry(y: int, m: int, bd: pd.DatetimeIndex) -> pd.Timestamp:
    """NYMEX CL: 3 business days before the 25th of the month before delivery (or before the last business day before the
    25th when the 25th is not a business day)."""
    pm = pd.Timestamp(y, m, 1) - pd.DateOffset(months=1)
    d25 = pd.Timestamp(pm.year, pm.month, 25)
    i = bd.searchsorted(d25, side="right") - 1  # the 25th, or the last business day before it when it is not one
    return bd[i - 3]


def brent_expiry(y: int, m: int) -> pd.Timestamp:
    """ICE Brent: last business day of the second month before delivery (contracts from Mar 2016); before that the business
    day before the day 15 days prior to the first day of the delivery month. UK holidays ignored (weekdays)."""
    first = pd.Timestamp(y, m, 1)
    if first >= pd.Timestamp(2016, 3, 1):
        e = first - pd.DateOffset(months=1) - pd.Timedelta(days=1)  # last calendar day of month M-2
        while e.weekday() >= 5:
            e -= pd.Timedelta(days=1)
        return e
    e = first - pd.Timedelta(days=15) - pd.Timedelta(days=1)
    while e.weekday() >= 5:
        e -= pd.Timedelta(days=1)
    return e


def front_months(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Front delivery month (as a month number y*12+m) of CL and BZ on each date: the first contract not yet expired."""
    bd = _us_bdays("2006-01-01", "2028-12-31")
    months = [(y, m) for y in range(2007, 2029) for m in range(1, 13)]
    we = np.array([wti_expiry(y, m, bd).value for y, m in months])
    be = np.array([brent_expiry(y, m).value for y, m in months])
    code = np.array([y * 12 + m for y, m in months])
    dv = dates.values.astype("datetime64[ns]").astype(np.int64)
    return pd.DataFrame({"cl": code[np.searchsorted(we, dv, side="left")], "bz": code[np.searchsorted(be, dv, side="left")]},
                        index=dates)


def cash_wti_brent(bz: pd.DataFrame, cl: pd.DataFrame) -> dict:
    """(b) raw front, (c) roll-adjusted front, (d) same-delivery-month (monthly), and the dollar spreads."""
    def close(df: pd.DataFrame) -> pd.Series:
        return (df.set_index("date") if "date" in df.columns else df).close

    d = pd.DataFrame({"bz": close(bz), "cl": close(cl)}).dropna()
    d.index = pd.to_datetime(d.index)
    d = d[(d.bz > 0) & (d.cl > 0)]  # drops CL=F -37.63 on 2020-04-20
    fm = front_months(d.index)
    d = d.join(fm.add_suffix("_m"))
    lbz, lcl = np.log(d.bz), np.log(d.cl)
    rbz, rcl = lbz.diff(), lcl.diff()
    roll_bz = (fm.bz.diff() != 0).astype(bool)  # first day a new delivery month is front
    roll_cl = (fm.cl.diff() != 0).astype(bool)
    roll_bz.iloc[0] = roll_cl.iloc[0] = False
    rbz_a, rcl_a = rbz.where(~roll_bz, 0.0).fillna(0.0), rcl.where(~roll_cl, 0.0).fillna(0.0)
    raw = (lbz - lcl).rename("s")
    adj = (raw.iloc[0] + (rbz_a - rcl_a).cumsum()).rename("s")
    same = d[fm.bz == fm.cl].copy()
    same["s"] = np.log(same.bz / same.cl)
    same["usd"] = same.bz - same.cl
    same["ym"] = same.index.to_period("M")
    monthly = same.groupby("ym").tail(1)
    diag = {
        "roll_days_bz": int(roll_bz.sum()), "roll_days_cl": int(roll_cl.sum()),
        "share_same_month_days": float(np.mean(fm.bz == fm.cl)),
        "mean_abs_ds_roll_days_bp": float(1e4 * (rbz - rcl)[roll_bz | roll_cl].abs().mean()),
        "mean_abs_ds_other_days_bp": float(1e4 * (rbz - rcl)[~(roll_bz | roll_cl)].abs().mean()),
    }
    return {"raw": raw, "adj": adj, "usd": (d.bz - d.cl).rename("usd"), "same_s": monthly.s, "same_usd": monthly.usd,
            "rbz_adj": rbz_a, "rcl_adj": rcl_a, "fm": fm, "diag": diag}


# ====================================================================== bands
def anchors(s: np.ndarray, hl: float) -> dict[str, np.ndarray]:
    """U = expanding mean of s through t-1; C = EWMA of s (half-life hl bars) through t-1."""
    ss = pd.Series(s)
    return {"U": ss.expanding(min_periods=20).mean().shift(1).to_numpy(),
            "C": ss.ewm(halflife=hl, min_periods=20).mean().shift(1).to_numpy()}


def rolling_sd(s: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(s).rolling(w, min_periods=w // 2).std().shift(1).to_numpy()


def garch_fit(y: np.ndarray) -> np.ndarray | None:
    """AR(1)-GARCH(1,1) Student-t on y (scaled x100). Returns (mu, phi, omega, alpha, beta) on the x100 scale."""
    from arch import arch_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = arch_model(100 * y, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        except Exception:  # noqa: BLE001
            return None
    p = r.params
    v = np.array([p.iloc[0], p.iloc[1], p["omega"], p["alpha[1]"], p["beta[1]"]], float)
    return v if np.all(np.isfinite(v)) else None


def garch_width(s: np.ndarray, refit: int, min_obs: int) -> tuple[np.ndarray, list]:
    """Point-in-time GARCH band unit for bar t: sigma(t+1|t) / sqrt(1 - phi^2) in s units, from parameters fitted on
    s[0..r) for the last refit point r <= t (expanding window). NaN before the first fit."""
    s = np.asarray(s, float)
    n = len(s)
    y = 100 * s
    out = np.full(n, np.nan)
    pts = list(range(min_obs, n, refit))
    params = [None] * n
    fits = []
    cur = None
    for r in pts:
        ok = np.isfinite(s[:r])
        f = garch_fit(s[:r][ok]) if ok.sum() >= min_obs else None
        cur = f if f is not None else cur
        fits.append((r, None if f is None else f.tolist()))
        for t in range(r, min(r + refit, n)):
            params[t] = cur
    sig2 = np.nan
    for t in range(1, n):
        pr = params[t]
        if pr is None or not (np.isfinite(y[t]) and np.isfinite(y[t - 1])):
            continue
        mu, phi, om, al, be = pr
        u = y[t] - mu - phi * y[t - 1]
        if not np.isfinite(sig2):
            sig2 = om / max(1 - al - be, 1e-3)
        sig2 = om + al * u * u + be * sig2  # sigma^2(t+1 | t)
        ph = min(abs(phi), PHI_CAP)
        out[t] = math.sqrt(sig2) / math.sqrt(1 - ph * ph) / 100
    return out, fits


def harness(p: S2.Panel, s: np.ndarray, widths: dict[str, np.ndarray], anc: dict[str, np.ndarray], stops: tuple,
            levels: dict[str, tuple[float, float]], periods: int, hist_mask_days: np.ndarray | None, K: int = 6) -> dict:
    """Every (anchor, width) variant x (k, stop) cell runs once over the whole history (signals are causal); the folds only
    choose the cell (training Sharpe) and score it out of sample. hist_mask_days: boolean per day, True = llm_in_sample
    history used for the folds (None = all days, exploratory); the rest is the holdout, read once."""
    nd = int(p.day[-1]) + 1
    cells = [(k, T) for k in K_GRID for T in stops]
    hist = np.ones(nd, bool) if hist_mask_days is None else hist_mask_days
    hdays = np.flatnonzero(hist)
    blocks = [g for g in np.array_split(hdays, K) if len(g)]
    kf = [(i,) for i in range(len(blocks))]
    cp = S2.cpcv_splits(len(blocks), 2)
    hold = np.flatnonzero(~hist)
    res = {}

    def sr(x: np.ndarray) -> float:
        x = np.asarray(x, float)
        return float(x.mean() / x.std(ddof=1) * math.sqrt(periods)) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0

    for a_nm, m in anc.items():
        e = s - m
        for w_nm, w in widths.items():
            runs = [S2.run_rule(p, e, w, k, T, 0, len(s)) for k, T in cells]
            v = {}
            for lv, (ca, cb) in levels.items():
                D = np.array([S2.net(r, ca, cb) for r in runs])  # (cells, days)
                fold = []
                for t in kf:
                    te = blocks[t[0]]
                    tr = np.setdiff1d(hdays, te)
                    b = int(np.argmax([sr(D[c, tr]) for c in range(len(cells))]))
                    x = D[b, te]
                    fold.append({"cell": b, "sharpe": sr(x), "pnl": float(x.sum()), "pnl_day": float(x.mean()),
                                 "maxdd": S2.max_dd(x), "pos": bool(x.sum() > 0)})
                is_s, oos_s = [], []
                for t in cp:
                    te = np.concatenate([blocks[i] for i in t])
                    tr = np.setdiff1d(hdays, te)
                    is_s.append([sr(D[c, tr]) for c in range(len(cells))])
                    oos_s.append([sr(D[c, te]) for c in range(len(cells))])
                row = {"median_sharpe": float(np.median([f["sharpe"] for f in fold])),
                       "median_pnl_day": float(np.median([f["pnl_day"] for f in fold])),
                       "median_maxdd": float(np.median([f["maxdd"] for f in fold])),
                       "pct_pos": float(np.mean([f["pos"] for f in fold])),
                       "pbo": S2.pbo(np.array(is_s), np.array(oos_s)), "folds": fold}
                if len(hold) >= 20 and hist_mask_days is not None:
                    b = int(np.argmax([sr(D[c, hdays]) for c in range(len(cells))]))
                    x = D[b, hold]
                    row["holdout"] = {"cell": b, "sharpe": sr(x), "pnl": float(x.sum()), "pnl_day": float(x.mean()),
                                      "maxdd": S2.max_dd(x), "days": int(len(hold))}
                if lv == "MT":
                    # the K-fold OOS stream (each day scored by the cell chosen without it) for the strategy gate
                    stream = np.full(nd, np.nan)
                    for t, f in zip(kf, fold):
                        stream[blocks[t[0]]] = D[f["cell"], blocks[t[0]]]
                    row["stream"] = stream[hdays].tolist()
                    row["variants"] = D[:, hdays].T.tolist()
                v[lv] = row
            v["trades"] = [r["n"] for r in runs]
            v["hold_bars"] = [r["hold"] / r["n"] if r["n"] else 0.0 for r in runs]
            res[f"{a_nm}{w_nm}"] = v
    res["cells"] = cells
    return res


def cash_panel(bz_ret: pd.Series, cl_ret: pd.Series, s: pd.Series) -> S2.Panel:
    """Daily Panel for the cash WTI-Brent (leg A = Brent, B = WTI), simple returns from exp() of the log returns."""
    idx = s.index
    n = len(idx)
    ps = S2.PS("CASH_BZ_CL", "BZ=F", "CL=F", "CTRL", identity="cash Brent - WTI")
    ra = np.expm1(bz_ret.reindex(idx).fillna(0).to_numpy())
    rb = np.expm1(cl_ret.reindex(idx).fillna(0).to_numpy())
    z = np.zeros(n)
    return S2.Panel(ps, pd.DatetimeIndex(idx), s.to_numpy(float), ra, rb, z, z.copy(), np.ones(n, bool), np.full(n, -1.0),
                    np.zeros((n, 4)), np.array([], int), np.arange(n), "a", {"levels": FUT_LEVELS})


def hourly(p: S2.Panel) -> tuple[S2.Panel, np.ndarray]:
    """Resample a SPREADS2 5 m Panel to hourly closes (bars at :55), compounding leg returns and summing funding."""
    m = p.idx.minute == 55
    pos = np.flatnonzero(m)
    pa, pb = np.cumprod(1 + p.ra), np.cumprod(1 + p.rb)
    ra = np.r_[0.0, pa[pos][1:] / pa[pos][:-1] - 1]
    rb = np.r_[0.0, pb[pos][1:] / pb[pos][:-1] - 1]
    cfa, cfb = np.cumsum(p.fa), np.cumsum(p.fb)
    fa = np.r_[cfa[pos[0]], np.diff(cfa[pos])]
    fb = np.r_[cfb[pos[0]], np.diff(cfb[pos])]
    force = np.unique(np.searchsorted(pos, p.force)) if len(p.force) else np.array([], int)
    force = force[force < len(pos)]
    h = S2.Panel(p.ps, p.idx[pos], p.d[pos], ra, rb, fa, fb, p.live[pos], p.hedge[pos], p.X[pos], force, p.day[pos], p.thin, p.costs)
    return h, pos
