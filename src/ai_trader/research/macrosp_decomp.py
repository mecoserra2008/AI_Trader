"""MACROSP_b / MACROSP_c (H-MACROSP-19..33 except the transformers): decomposition menu, hierarchical-cluster block
factors, interactions, curvature, business-cycle phase features, assumption checks and spectral (elliptic) diagnostics.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_decomp run          # real-time pseudo-OOS
    ... diagnostics      # assumption checks, VIF / condition numbers, spectral coherence / phase, ellipses
    ... evaluate [--record]   # MACROSP_NB and MACROSP_INT verdicts (needs the transformer run for 24, 25, 29, 30)

Same design as macrosp_national (origins = FRED-MD vintages, known day 7 of v+1; L = last month of the target at T;
direct forecasts of c_h; actual = national_oos actuals). Horizons h in {1, 3, 6, 12}.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal, stats

from ai_trader.research import macro_models as mm
from ai_trader.research import macrosp_data as dt
from ai_trader.research import macrosp_national as nat

HS = (1, 3, 6, 12)
NBLOCK = 8
RAW = dt.RAW


# ====================================================================== pure helpers (tested)


def direct_h(pi: np.ndarray, extra: np.ndarray | None, hs=HS, pmax: int = 12) -> dict[int, float]:
    """c_h for h in hs from direct regressions on [1, pi lags (p by BIC), extra]; extra rows must be finite."""
    out = {}
    for h in hs:
        best = (math.inf, 0.0)
        for p in range(1, pmax + 1):
            y, X, x0 = nat.direct_design(pi, h, p, extra)
            if len(y) < 3 * X.shape[1] + 10:
                continue
            b, bic = nat.bic_ols(y, X)
            if bic < best[0]:
                best = (bic, float(x0 @ b))
        out[h] = best[1]
    return out


def onatski(Z: np.ndarray, rmax: int = 8, iters: int = 10) -> int:
    """Onatski (2010) edge-distribution estimator of the number of factors."""
    T, N = Z.shape
    ev = np.sort(np.linalg.eigvalsh(Z.T @ Z / T))[::-1]
    j = rmax + 1
    r = 0
    for _ in range(iters):
        yv = ev[j - 1:j + 4]
        xv = (np.arange(j - 1, j + 4)) ** (2 / 3)
        beta = np.polyfit(xv, yv, 1)[0]
        delta = 2 * abs(beta)
        diffs = ev[:rmax] - ev[1:rmax + 1]
        idx = np.where(diffs >= delta)[0]
        r_new = int(idx.max() + 1) if len(idx) else 0
        if r_new == r and _ > 0:
            break
        r = r_new
        j = r + 1
    return r


def block_factors(Z: np.ndarray, k: int = NBLOCK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average-linkage clustering of the columns on 1 - |corr|, cut at k clusters; first PC per cluster (sign: positive
    mean loading). Returns (factors (T, k), labels (N,), linkage matrix)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    C = np.corrcoef(Z, rowvar=False)
    Dm = 1 - np.abs(C)
    np.fill_diagonal(Dm, 0.0)
    Lk = linkage(squareform(Dm, checks=False), method="average")
    lab = fcluster(Lk, k, criterion="maxclust")
    F = np.zeros((Z.shape[0], k))
    for c in range(1, k + 1):
        cols = np.where(lab == c)[0]
        if len(cols) == 0:
            continue
        X = Z[:, cols]
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        f = U[:, 0] * S[0] / math.sqrt(len(X))
        F[:, c - 1] = f if Vt[0].mean() >= 0 else -f
    return F, lab, Lk


def partial_out(y: np.ndarray, X: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residuals of y and of every column of X on A (Frisch-Waugh)."""
    P = np.linalg.pinv(A)
    return y - A @ (P @ y), X - A @ (P @ X)


def targeted_t(y: np.ndarray, X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """t-stat of each column of X when added alone to the regression of y on A."""
    yr, Xr = partial_out(y, X, A)
    sxx = (Xr**2).sum(0)
    b = (Xr * yr[:, None]).sum(0) / np.where(sxx > 0, sxx, np.inf)
    e = yr[:, None] - Xr * b
    s2 = (e**2).sum(0) / max(len(y) - A.shape[1] - 1, 1)
    return b / np.sqrt(s2 / np.where(sxx > 0, sxx, np.inf))


def vif(X: np.ndarray) -> np.ndarray:
    C = np.corrcoef(X, rowvar=False)
    return np.diag(np.linalg.pinv(C))


def cond_number(X: np.ndarray) -> float:
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    s = np.linalg.svd(Xs, compute_uv=False)
    return float(s.max() / max(s.min(), 1e-12))


def realtime_cycle(u: np.ndarray, start: int = 120, low: int = 18, high: int = 96) -> np.ndarray:
    """Endpoint (one-sided) Christiano-Fitzgerald cycle: element t uses only u[:t+1]."""
    from statsmodels.tsa.filters.cf_filter import cffilter
    out = np.full(len(u), np.nan)
    for t in range(start, len(u)):
        c, _ = cffilter(u[: t + 1], low=low, high=high, drift=True)
        out[t] = c[-1]
    return out


def cycle_phase(c: np.ndarray, period: float = 48.0) -> np.ndarray:
    dc = np.r_[np.nan, np.diff(c)]
    return np.arctan2(dc * period / (2 * math.pi), c)


def ellipse_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Covariance ellipse of a phase-plane loop plus its rotation sense (signed area; > 0 = counter-clockwise)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    C = np.cov(x, y)
    w, v = np.linalg.eigh(C)
    ang = math.degrees(math.atan2(v[1, 1], v[0, 1]))
    area = 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
    return {"axis_major": float(2 * math.sqrt(w[1])), "axis_minor": float(2 * math.sqrt(max(w[0], 0))), "angle_deg": ang,
            "eccentricity": float(math.sqrt(1 - w[0] / w[1])) if w[1] > 0 else float("nan"), "signed_area": area, "corr": float(np.corrcoef(x, y)[0, 1])}


def cross_spectrum(x: np.ndarray, y: np.ndarray, band=(18, 96), nperseg: int = 256) -> dict[str, Any]:
    """Coherence and phase lead of x over y (months) at business-cycle periods (Welch CSD, detrended segments)."""
    f, Pxy = signal.csd(x, y, nperseg=nperseg, detrend="linear")
    _, Pxx = signal.welch(x, nperseg=nperseg, detrend="linear")
    _, Pyy = signal.welch(y, nperseg=nperseg, detrend="linear")
    coh = np.abs(Pxy) ** 2 / (Pxx * Pyy)
    ph = np.angle(Pxy)
    per = np.where(f > 0, 1 / np.where(f > 0, f, 1), np.inf)
    m = (per >= band[0]) & (per <= band[1])
    lead = ph / (2 * math.pi * np.where(f > 0, f, np.inf))
    w = coh[m] / coh[m].sum()
    return {"freq": f.tolist(), "coherence": coh.tolist(), "phase": ph.tolist(), "band_coherence": float(coh[m].mean()),
            "band_lead_months": float(np.sum(w * lead[m])), "nperseg": nperseg}


# ====================================================================== inputs


def _fredgraph(sid: str) -> dict[int, float]:
    df = pd.read_csv(RAW / f"fg_{sid}.csv")
    df.columns = ["d", "v"]
    df["v"] = pd.to_numeric(df.v, errors="coerce")
    return {dt.mi(pd.Timestamp(d).date()): float(v) for d, v in zip(df.d, df.v) if np.isfinite(v)}


class Inputs:
    def __init__(self) -> None:
        self.V = dt.lake_vintages(list(dt.TARGETS.values()) + ["UNRATE", "NROU"])
        self.fac = pd.read_parquet(dt.D / "md_factors.parquet", columns=["vintage", "r_icp2"]).groupby("vintage").r_icp2.first().to_dict()
        self.mich = _fredgraph("MICH")
        pcdg, pcnd, pce = _fredgraph("PCDG"), _fredgraph("PCND"), _fredgraph("PCE")
        self.gshare = {k: 100 * (pcdg[k] + pcnd[k]) / pce[k] for k in pce if k in pcdg and k in pcnd}
        self.oil = dt.oil_monthly()
        # real-time UNRATE cycle: month t uses the UNRATE vintage known one month + 10 days after t
        V = self.V
        lv = mm.series_asof(V, "UNRATE", datetime.now(UTC), log=False)
        ks = sorted(lv)
        cyc = {}
        from statsmodels.tsa.filters.cf_filter import cffilter
        for t in ks:
            if t < ks[0] + 120:
                continue
            tt = mm.utc(dt.im(t + 1) + timedelta(days=10))
            u = mm.series_asof(V, "UNRATE", tt, log=False)
            arr = np.array([u[k] for k in sorted(u) if k <= t])
            if len(arr) < 120:
                continue
            c, _ = cffilter(arr, low=18, high=96, drift=True)
            cyc[t] = float(c[-1])
        self.cycle = cyc


def _series(d: dict[int, float], months: np.ndarray, known_upto: int) -> np.ndarray:
    s = pd.Series({k: v for k, v in d.items() if k <= known_upto})
    return s.reindex(months).ffill().to_numpy()


def _trim(pi: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(E).all(1)
    if not ok[-1]:
        raise ValueError("regressor missing at origin")
    bad = np.where(~ok)[0]
    s = bad[-1] + 1 if len(bad) else 0
    return pi[s:], E[s:]


# ====================================================================== run


def run(log=print) -> pd.DataFrame:
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import SparsePCA
    I = Inputs()
    now = datetime.now(UTC)
    files = dt.md_vintage_files()
    vint = [v for v in files if v >= nat.ORIGIN_START - 1 and dt.md_known(v) <= now]
    rows, blocks, meta = [], [], []
    pct = lambda d: 100.0 * (math.exp(d / 100.0) - 1.0)  # noqa: E731
    for i, v in enumerate(vint):
        T = dt.md_known(v)
        vals, tc = dt.read_md(*files[v])
        X = dt.md_transformed(vals, tc, dt.FACTOR_START)
        X = X.loc[:, X.notna().mean() >= 0.75]
        X = X.loc[X.notna().sum(axis=1) >= 0.5 * X.shape[1]]
        F8, _, Z = dt.em_pca(X.to_numpy(), dt.RMAX)
        mon = np.asarray(X.index)
        r_ic = int(I.fac.get(v, 8))
        r_on = max(onatski(Z, dt.RMAX), 1)
        sp = SparsePCA(n_components=4, alpha=1.0, max_iter=60, random_state=0).fit(Z)
        SPC = sp.transform(Z)
        BF, lab, _ = block_factors(Z, NBLOCK)
        blocks.append(np.column_stack([np.full(len(mon), v), mon, BF]))
        meta.append({"vintage": v, "r_icp2": r_ic, "r_onatski": r_on, "n_series": X.shape[1],
                     "cluster_sizes": np.bincount(lab, minlength=NBLOCK + 1)[1:].tolist()})
        u = mm.series_asof(I.V, "UNRATE", T, log=False)
        nr = mm.series_asof(I.V, "NROU", T, log=False)
        nrm = {}
        for k, x in nr.items():  # quarterly -> months of the quarter
            for j in range(3):
                nrm[k + j] = x
        for n, sid in dt.TARGETS.items():
            ell = {k: 100 * math.log(x) for k, x in mm.series_asof(I.V, sid, T).items() if x > 0}
            pi, L = nat.series_window(ell, nat.EST_START)
            months = np.arange(nat.EST_START, L + 1)
            fac = lambda A: pd.DataFrame(A, index=mon).reindex(months).ffill().to_numpy()  # noqa: E731
            F = fac(F8)
            fc: dict[str, dict[int, float]] = {}
            fc["DI_ON"] = direct_h(*_trim(pi, F[:, :r_on]))
            lagged = np.column_stack([F[:, :r_ic], np.roll(F[:, :3], 1, 0), np.roll(F[:, :3], 2, 0)])
            lagged[:2] = np.nan
            fc["DI_LAG"] = direct_h(*_trim(pi, lagged))
            fc["SPCA"] = direct_h(*_trim(pi, fac(SPC)))
            fc["BLOCK"] = direct_h(*_trim(pi, fac(BF)))
            Zm = fac(Z)
            # targeted predictors and PLS: chosen per h on the training rows only
            tp, pl = {}, {}
            for h in HS:
                y, A, _ = nat.direct_design(pi, h, 3)
                ts = np.arange(2, len(pi) - h)
                Xt = Zm[ts]
                okr = np.isfinite(Xt).all(1)
                tst = targeted_t(y[okr], Xt[okr], A[okr])
                sel = np.where(np.abs(tst) > 1.65)[0]
                if len(sel) < 5:
                    sel = np.argsort(-np.abs(tst))[:5]
                S = Zm[:, sel]
                mu, sd = np.nanmean(S[ts][okr], 0), np.nanstd(S[ts][okr], 0)
                Sz = (S - mu) / np.where(sd > 0, sd, 1)
                _, _, Vt = np.linalg.svd(np.nan_to_num(Sz[ts][okr]), full_matrices=False)
                tp[h] = direct_h(*_trim(pi, Sz @ Vt[:3].T), hs=(h,))[h]
                yr, Xr = partial_out(y[okr], Xt[okr], A[okr])
                p = PLSRegression(n_components=2, scale=False).fit(Xr, yr)
                comps = p.transform(np.nan_to_num(Zm - Xt[okr].mean(0)))
                pl[h] = direct_h(*_trim(pi, comps), hs=(h,))[h]
            fc["TP"], fc["PLS"] = tp, pl
            # phase features (real-time UNRATE cycle)
            cyc = pd.Series(I.cycle).reindex(months).to_numpy()
            ph = cycle_phase(cyc)
            fc["PHASE"] = direct_h(*_trim(pi, np.column_stack([cyc, np.sin(ph), np.cos(ph)])))
            # curvature and interactions
            ug = np.array([u.get(k, np.nan) - nrm.get(k, np.nan) for k in months])
            ug = pd.Series(ug).ffill().to_numpy()
            fc["CURV_BASE"] = direct_h(*_trim(pi, ug[:, None]))
            fc["CURV"] = direct_h(*_trim(pi, np.column_stack([ug, ug**2])))
            known_m = max(k for k in I.mich if mm.utc(dt.im(k + 1)) <= T)
            mi_ = _series(I.mich, months, known_m)
            fc["I1_BASE"] = direct_h(*_trim(pi, np.column_stack([ug, mi_])))
            fc["I1"] = direct_h(*_trim(pi, np.column_stack([ug, mi_, (ug - np.nanmean(ug)) * (mi_ - np.nanmean(mi_))])))
            known_o = max(k for k in I.oil if mm.utc(dt.im(k + 1)) <= T)
            oil = _series(I.oil, months, known_o)
            o12 = 100 * (np.log(oil) - np.log(np.r_[np.full(12, np.nan), oil[:-12]]))
            known_g = max(k for k in I.gshare if mm.utc(dt.im(k + 2)) <= T)
            gs = _series(I.gshare, months, known_g)
            fc["I2_BASE"] = direct_h(*_trim(pi, np.column_stack([o12, gs])))
            fc["I2"] = direct_h(*_trim(pi, np.column_stack([o12, gs, (o12 - np.nanmean(o12)) * (gs - np.nanmean(gs))])))
            for m, d in fc.items():
                for h, c in d.items():
                    rows.append((v, n, m, h, L, L + h, c, pct(ell[L] + c - ell[L + h - 12])))
        if i % 24 == 0:
            log(f"  decomp origin {dt.im(v)} r_ic {r_ic} r_on {r_on} ({i + 1}/{len(vint)})")
    df = pd.DataFrame(rows, columns=["vintage", "target", "model", "h", "L", "month", "f_c", "f_yoy"])
    df.to_parquet(dt.D / "decomp_oos.parquet")
    B = pd.DataFrame(np.vstack(blocks), columns=["vintage", "month"] + [f"B{j + 1}" for j in range(NBLOCK)])
    B[["vintage", "month"]] = B[["vintage", "month"]].astype(int)
    B.to_parquet(dt.D / "block_factors.parquet")
    pd.DataFrame(meta).to_parquet(dt.D / "decomp_meta.parquet")
    return df


# ====================================================================== diagnostics (assumptions, VIF, spectral)


def _adf_kpss(x: np.ndarray) -> dict[str, float]:
    from statsmodels.tsa.stattools import adfuller, kpss
    x = x[np.isfinite(x)]
    a = adfuller(x, autolag="AIC")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = kpss(x, regression="c", nlags="auto")
    return {"adf_stat": float(a[0]), "adf_p": float(a[1]), "kpss_stat": float(k[0]), "kpss_p": float(k[1]),
            "verdict": "stationary" if (a[1] < 0.05 and k[1] > 0.05) else ("unit root" if (a[1] >= 0.05 and k[1] <= 0.05) else "ambiguous")}


def diagnostics() -> dict[str, Any]:
    from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: F401
    V = dt.lake_vintages(list(dt.TARGETS.values()) + ["UNRATE"])
    now = datetime.now(UTC)
    res: dict[str, Any] = {"stationarity": {}, "ar_residuals": {}, "bvar": {}, "vif": {}, "spectral": {}, "ellipses": {}}
    # 1. stationarity of targets (m/m and YoY), UNRATE and its change
    ser = {}
    for n, sid in dt.TARGETS.items():
        lv = mm.series_asof(V, sid, now)
        ks = sorted(k for k in lv if k >= nat.EST_START)
        mmv = np.array([100 * math.log(lv[k] / lv[k - 1]) for k in ks])
        yy = np.array([100 * math.log(lv[k] / lv[k - 12]) for k in ks])
        ser[n] = (np.array(ks), mmv)
        res["stationarity"][f"{n} m/m"] = _adf_kpss(mmv)
        res["stationarity"][f"{n} YoY"] = _adf_kpss(yy)
    ur = mm.series_asof(V, "UNRATE", now, log=False)
    uk = sorted(k for k in ur if k >= nat.EST_START)
    res["stationarity"]["UNRATE level"] = _adf_kpss(np.array([ur[k] for k in uk]))
    res["stationarity"]["UNRATE change"] = _adf_kpss(np.array([ur[k] - ur[k - 1] for k in uk]))
    B = pd.read_parquet(dt.D / "block_factors.parquet")
    Bl = B[B.vintage == B.vintage.max()].set_index("month")
    for c in [f"B{j + 1}" for j in range(NBLOCK)]:
        res["stationarity"][f"block factor {c}"] = _adf_kpss(Bl[c].to_numpy())
    # 2. AR direct residual diagnostics (latest vintage), h = 1 and 12, every target
    for n, (ks, pi) in ser.items():
        for h in (1, 12):
            best = None
            for p in range(1, 13):
                y, X, _ = nat.direct_design(pi, h, p)
                b, bic = nat.bic_ols(y, X)
                if best is None or bic < best[0]:
                    best = (bic, p, y, X, b)
            _, p, y, X, b = best
            e = y - X @ b
            mon = ks[p - 1:len(pi) - h]
            from statsmodels.stats.diagnostic import acorr_ljungbox, breaks_cusumolsresid, het_arch
            lb = acorr_ljungbox(e, lags=[12, 24], return_df=True)
            arch = het_arch(e, nlags=12)
            jb = stats.jarque_bera(e)
            cus = breaks_cusumolsresid(e, ddof=X.shape[1])
            k0 = dt.mi(date(2020, 3, 1))
            d = mon >= k0
            ssr = lambda Xa, ya: float(np.sum((ya - Xa @ np.linalg.lstsq(Xa, ya, rcond=None)[0]) ** 2))  # noqa: E731
            s0 = ssr(X, y)
            s1 = ssr(X[~d], y[~d]) + ssr(X[d], y[d])
            kk = X.shape[1]
            chow = ((s0 - s1) / kk) / (s1 / (len(y) - 2 * kk))
            # sup-F (Quandt-Andrews), 15% trimming
            sups = []
            for j in range(int(0.15 * len(y)), int(0.85 * len(y)), 3):
                s1j = ssr(X[:j], y[:j]) + ssr(X[j:], y[j:])
                sups.append((((s0 - s1j) / kk) / (s1j / (len(y) - 2 * kk)), int(mon[j])))
            sf = max(sups)
            res["ar_residuals"][f"{n} h{h}"] = {"p": p, "n": len(e), "lb12_p": float(lb.lb_pvalue.iloc[0]), "lb24_p": float(lb.lb_pvalue.iloc[1]),
                                                "arch12_p": float(arch[1]), "jb_p": float(jb.pvalue), "excess_kurt": float(stats.kurtosis(e)),
                                                "t_df": mm.t_fit(e)[0], "cusum_p": float(cus[1]), "chow2020_F": float(chow),
                                                "chow2020_p": float(stats.f.sf(chow, kk, len(y) - 2 * kk)), "supF": float(sf[0]),
                                                "supF_month": dt.im(sf[1]).isoformat()[:7]}
    # 3. BVAR stability (latest vintage system as in macrosp_national)
    oil = dt.oil_monthly()
    ell = {n: {k: 100 * math.log(x) for k, x in mm.series_asof(V, sid, now).items()} for n, sid in dt.TARGETS.items()}
    Lc = min(min(max(e) for e in ell.values()), max(ur), max(oil) - 1)
    b0 = max(nat.EST_START, min(oil) + 1)
    cols = [[ell[n][k] - ell[n][k - 1] for k in range(b0, Lc + 1)] for n in dt.TARGETS]
    cols.append([ur[k] - ur[k - 1] for k in range(b0, Lc + 1)])
    cols.append([100 * math.log(oil[k] / oil[k - 1]) for k in range(b0, Lc + 1)])
    Y = np.array(cols).T
    Bm = mm.var_minnesota_fit(Y, 6, 0.2)
    k = Y.shape[1]
    A = np.zeros((k * 6, k * 6))
    A[:k] = Bm[1:].T
    A[k:, :-k] = np.eye(k * 5)
    roots = np.abs(np.linalg.eigvals(A))
    res["bvar"] = {"max_root_modulus": float(roots.max()), "stable": bool(roots.max() < 1), "n_roots_above_0.95": int((roots > 0.95).sum())}
    # 4. multicollinearity before / after compression (latest vintage)
    files = dt.md_vintage_files()
    v = max(files)
    vals, tc = dt.read_md(*files[v])
    Xp = dt.md_transformed(vals, tc, dt.FACTOR_START)
    Xp = Xp.loc[:, Xp.notna().mean() >= 0.75]
    Xp = Xp.loc[Xp.notna().sum(axis=1) >= 0.5 * Xp.shape[1]]
    F8, _, Z = dt.em_pca(Xp.to_numpy(), dt.RMAX)
    BF, lab, Lk = block_factors(Z, NBLOCK)
    vr = vif(Z)
    res["vif"] = {"raw_panel": {"n": Z.shape[1], "cond": cond_number(Z), "vif_median": float(np.median(vr)), "vif_max": float(vr.max()),
                                "share_vif_gt_10": float((vr > 10).mean())},
                  "pca8": {"cond": cond_number(F8), "vif_max": float(vif(F8).max())},
                  "block8": {"cond": cond_number(BF), "vif_max": float(vif(BF).max()), "vif": vif(BF).tolist()},
                  "clusters": {int(c): list(Xp.columns[lab == c]) for c in range(1, NBLOCK + 1)}}
    # PCA scree and Onatski for the latest vintage
    ev = np.sort(np.linalg.eigvalsh(Z.T @ Z / len(Z)))[::-1]
    res["scree"] = {"eig": ev[:20].tolist(), "share": (ev[:20] / ev.sum()).tolist(), "onatski": onatski(Z), "icp2": dt.bai_ng_icp2_em(Xp.to_numpy(), 8)}
    np.save(dt.D / "linkage_latest.npy", Lk)
    (dt.D / "linkage_labels.json").write_text(json.dumps(list(Xp.columns)))
    load = np.array([[np.corrcoef(Z[:, j], F8[:, i])[0, 1] for i in range(8)] for j in range(Z.shape[1])])
    pd.DataFrame(load, index=Xp.columns, columns=[f"F{i + 1}" for i in range(8)]).to_parquet(dt.D / "tables" / "pca_loadings_latest.parquet")
    pd.DataFrame({"series": Xp.columns, "cluster": lab}).to_parquet(dt.D / "tables" / "clusters_latest.parquet")
    # 5. spectral coherence / phase and phase-plane ellipses (latest vintage, 1985+)
    from statsmodels.tsa.filters.cf_filter import cffilter
    ip = vals["INDPRO"].dropna()
    ipk = np.asarray(ip.index)
    slope = (vals["GS10"] - vals["TB3MS"]).dropna()
    core = ell["CORE_PCE"]
    cpi = ell["CPI"]
    common = [k for k in range(nat.EST_START, Lc + 1) if k in ur and k - 12 in core and k in ip.index and k - 12 in ip.index and k in slope.index]
    cm = np.array(common)
    u_ = np.array([ur[k] for k in common])
    pce_y = np.array([core[k] - core[k - 12] for k in common])
    cpi_y = np.array([cpi[k] - cpi[k - 12] for k in common])
    ip_l = np.log(ip.loc[common].to_numpy())
    ip_cyc, _ = cffilter(ip_l * 100, low=18, high=96, drift=True)
    ip_g = 100 * (np.log(ip.loc[common].to_numpy()) - np.log(ip.loc[[k - 12 for k in common]].to_numpy()))
    sl = slope.loc[common].to_numpy()
    pairs = {"UNRATE -> core PCE YoY": (u_, pce_y), "IP cycle -> CPI YoY": (ip_cyc, cpi_y), "10y-3m slope -> IP growth": (sl, ip_g)}
    for name, (x, y) in pairs.items():
        cs = cross_spectrum(x - x.mean(), y - y.mean())
        res["spectral"][name] = {k_: v_ for k_, v_ in cs.items() if k_ in ("band_coherence", "band_lead_months")}
        res["spectral"][name]["curve"] = {"period": [1 / f if f > 0 else None for f in cs["freq"]], "coherence": cs["coherence"], "phase": cs["phase"]}
        xc, _ = cffilter(x, low=18, high=96, drift=True)
        yc, _ = cffilter(y, low=18, high=96, drift=True)
        res["ellipses"][name] = {**ellipse_fit(xc, yc), "months": [int(m) for m in cm], "x": xc.tolist(), "y": yc.tolist()}
    # 6. natural-spline Phillips curve (descriptive): core PCE YoY 12 m ahead on u_gap, latest vintage
    (dt.D / "diagnostics.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# ====================================================================== spatial extras (H-MACROSP-28, 33) + spatial diagnostics


def panel_lm(y: np.ndarray, X: np.ndarray, W: np.ndarray) -> dict[str, float]:
    """Panel LM-lag / LM-error (and robust versions) on two-way FE OLS residuals (Elhorst 2014, Anselin 1988)."""
    from ai_trader.research import macrosp_spatial as sp
    T, N = y.shape
    ys, Xs = sp.demean2(y), sp.demean2(X)
    Xf = Xs.reshape(-1, Xs.shape[2])
    yf = ys.ravel()
    b, *_ = np.linalg.lstsq(Xf, yf, rcond=None)
    e = yf - Xf @ b
    s2 = e @ e / (N * T)
    IW = lambda v: np.einsum("ij,tj->ti", W, v.reshape(T, N)).ravel()  # noqa: E731
    Wy, We = IW(yf), IW(e)
    TW = np.trace(W.T @ W + W @ W)
    WXb = IW(Xf @ b)
    M = np.eye(len(yf)) - Xf @ np.linalg.pinv(Xf)
    J = (WXb @ (M @ WXb) + T * TW * s2) / s2
    lag = (e @ Wy / s2) ** 2 / J
    err = (e @ We / s2) ** 2 / (T * TW)
    rlag = (e @ Wy / s2 - e @ We / s2) ** 2 / (J - T * TW)
    rerr = (e @ We / s2 - T * TW / J * (e @ Wy / s2)) ** 2 / (T * TW * (1 - T * TW / J))
    p = lambda s: float(stats.chi2.sf(s, 1))  # noqa: E731
    return {"LM_lag": float(lag), "p_lag": p(lag), "LM_err": float(err), "p_err": p(err), "RLM_lag": float(rlag), "p_rlag": p(rlag),
            "RLM_err": float(rerr), "p_rerr": p(rerr)}


def spatial_extras(reps: int = 499) -> dict[str, Any]:
    from ai_trader.research import macrosp_spatial as sp
    Wd = sp.weights()
    W = Wd["W_div"]
    dp = sp.division_panel()
    core, u = dp["core"], dp["u"]
    months = [k for k in core.index if (k - 12) in u.index and np.isfinite(u.loc[k - 12]).all()]
    ins = [k for k in months if k < sp.HOLDOUT]
    y = core.loc[ins].to_numpy()
    U = u.loc[[k - 12 for k in ins]].to_numpy()
    WU = U @ W.T
    inter = (WU - WU.mean()) * (U - U.mean())
    med = np.median(U, axis=0)
    tight = (U - U.mean()) * (U < med)
    res: dict[str, Any] = {"lm_division": panel_lm(y, U[:, :, None], W)}
    for name, extra in (("int_WuXu", inter), ("thr_tight", tight)):
        X = np.stack([U, extra], axis=2)
        lin = sp.spatial_panel_ml(y, U[:, :, None], W, "sdm")
        f = sp.spatial_panel_ml(y, X, W, "sdm")
        rng = np.random.default_rng(sp.SEED)
        draws = []
        for _ in range(reps):
            idx = sp.block_indices(len(y), 12, rng)
            fb = sp.spatial_panel_ml(y[idx], X[idx], W, "sdm")
            draws.append(fb["beta"][1])
        d = np.array(draws)
        c = d - d.mean() + f["beta"][1]
        res[name] = {"coef": float(f["beta"][1]), "se": float(d.std(ddof=1)), "p_two": float(min(1.0, 2 * min((c >= 0).mean(), (c <= 0).mean()))),
                     "p_neg": float((c >= 0).mean()), "beta_u": float(f["beta"][0]), "rho": f["rho"], "lr_vs_linear": sp.lr(f["loglik"], lin["loglik"], 2)}
    # residual Moran's I of the selected SDM, per month (spatial assumption check)
    fit = sp.spatial_panel_ml(y, U[:, :, None], W, "sdm")
    ys = sp.demean2(y)
    Xa = np.concatenate([U[:, :, None], np.einsum("ij,tjk->tik", W, U[:, :, None])], axis=2)
    Xs = sp.demean2(Xa)
    e = ys - fit["rho"] * (ys @ W.T) - Xs @ np.r_[fit["beta"], fit["theta"]]
    rng = np.random.default_rng(1)
    mi = [sp.moran_perm(e[t], W, 199, rng) for t in range(len(e))]
    res["resid_moran_division_sdm"] = {"share_p05": float(np.mean([p < 0.05 for _, p in mi])), "mean_I": float(np.mean([i for i, _ in mi]))}
    # state annual panel LM tests
    ls = dt.latest_states()
    ir = ls[ls.series_id.str.endswith("IRPD")].assign(st=lambda d_: d_.series_id.str[:2], y=lambda d_: [o.year for o in d_.obs])
    ir = ir.pivot_table(index="y", columns="st", values="value")[dt.ABBR]
    pi = 100 * np.log(ir).diff().dropna()
    ur = sp.state_ur_latest()
    ua = ur.groupby([dt.im(k).year for k in ur.index]).mean()
    yrs = [y0 for y0 in pi.index if (y0 - 1) in ua.index]
    res["lm_state_irpd"] = panel_lm(pi.loc[yrs].to_numpy(), ua.loc[[y0 - 1 for y0 in yrs]].to_numpy()[:, :, None], Wd["W_state"])
    (dt.D / "spatial_extras.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# ====================================================================== evaluation


NB = {"H-MACROSP-19": ("CORE_PCE", "TP", "AR", 12), "H-MACROSP-20": ("CORE_PCE", "PLS", "AR", 12),
      "H-MACROSP-21": ("CPI", "BLOCK", "DI", 3), "H-MACROSP-22": ("CPI", "SPCA", "AR", 3), "H-MACROSP-23": ("CORE_CPI", "DI_LAG", "DI", 6),
      "H-MACROSP-24": ("CPI", "TRF", "AR", 3), "H-MACROSP-25": ("CORE_PCE", "TRF", "AR", 12), "H-MACROSP-29": ("CPI", "FTRF", "AR", 3),
      "H-MACROSP-30": ("CORE_PCE", "FTRF", "TRF", 12), "H-MACROSP-31": ("CORE_PCE", "PHASE", "AR", 12)}
INT = {"H-MACROSP-26": ("CORE_PCE", "I1", "I1_BASE", 12), "H-MACROSP-27": ("CORE_CPI", "I2", "I2_BASE", 6),
       "H-MACROSP-32": ("CORE_PCE", "CURV", "CURV_BASE", 12)}


def combined() -> pd.DataFrame:
    base = pd.read_parquet(dt.D / "national_oos.parquet", columns=["vintage", "target", "model", "h", "L", "month", "f_c", "f_yoy", "a_yoy"])
    base = base[base.h.isin(HS)]
    act = base[base.model == "AR"][["vintage", "target", "h", "a_yoy"]]
    parts = [base]
    for f in ("decomp_oos.parquet", "trf_oos.parquet"):
        p = dt.D / f
        if p.exists():
            d = pd.read_parquet(p)
            if "seed" in d.columns:
                spread = d.groupby(["vintage", "target", "model", "h"]).f_yoy.std().rename("seed_sd")
                d = d.groupby(["vintage", "target", "model", "h", "L", "month"], as_index=False)[["f_c", "f_yoy"]].mean()
                d = d.merge(spread.reset_index(), on=["vintage", "target", "model", "h"])
            parts.append(d.merge(act, on=["vintage", "target", "h"], how="left"))
    return pd.concat(parts, ignore_index=True)


def evaluate(record: bool = False) -> dict[str, Any]:
    df = combined()
    sx = json.loads((dt.D / "spatial_extras.json").read_text()) if (dt.D / "spatial_extras.json").exists() else {}
    out: dict[str, Any] = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        cmp = {}
        for hid, (t, m, b, h) in {**NB, **INT}.items():
            if m in set(df.model) and b in set(df.model):
                cmp[hid] = nat.compare(df, t, m, b, h, seg=seg)
                cmp[hid].update(model=m, bench=b, target=t, h=h)
        if seg == "llm_in_sample" and sx:
            for hid, key, side in (("H-MACROSP-28", "int_WuXu", "p_two"), ("H-MACROSP-33", "thr_tight", "p_neg")):
                r = sx[key]
                cmp[hid] = {"coef": r["coef"], "se": r["se"], "p_better": r[side], "p_worse": float("nan"), "ratio": -1.0 if (side == "p_two" or r["coef"] < 0) else 1.0,
                            "lr_vs_linear": r["lr_vs_linear"], "n": 90}
        for fam in (NB, {**INT, "H-MACROSP-28": None, "H-MACROSP-33": None}):
            ids = [k for k in fam if k in cmp]
            hb = nat.holm({k: cmp[k]["p_better"] for k in ids})
            hw = nat.holm({k: cmp[k].get("p_worse", float("nan")) for k in ids})
            for k in ids:
                c = cmp[k]
                c["p_better_holm"], c["p_worse_holm"] = hb[k], hw[k]
                if seg == "llm_in_sample":
                    v = ("supports" if c["ratio"] < 1 and c["p_better_holm"] < 0.05 else
                         "contradicts" if c["ratio"] > 1 and np.isfinite(c["p_worse_holm"]) and c["p_worse_holm"] < 0.05 else "inconclusive")
                else:
                    v = "supports" if (c["ratio"] < 1 and np.isfinite(c["p_better_holm"]) and c["p_better_holm"] < 0.05) else "inconclusive"
                c["verdict"] = v
        out[seg] = cmp
    # full exploratory table: every new model vs AR (YoY), plus TRF seed spread
    rows = []
    for t in dt.TARGETS:
        for h in HS:
            for m in sorted(set(df.model) - {"AR"}):
                c = nat.compare(df, t, m, "AR", h)
                rows.append({"target": t, "h": h, "model": m, **c})
    g = pd.DataFrame(rows)
    g["p_better_holm_grid"] = list(nat.holm(dict(zip(g.index.astype(str), g.p_better))).values())
    g.to_parquet(dt.D / "tables" / "decomp_grid_in.parquet")
    if "seed_sd" in df.columns:
        out["seed_spread"] = df[df.model.isin(["TRF", "FTRF"])].groupby(["model", "target", "h"]).seed_sd.mean().round(4).reset_index().to_dict(orient="records")
    (dt.D / "decomp_eval.json").write_text(json.dumps(out, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        for seg in ("llm_in_sample", "clean_holdout"):
            for hid, c in out[seg].items():
                rec(hid, seg, c["verdict"], {k: v for k, v in c.items() if k != "verdict"}, data="data/research/macrosp/decomp_eval.json",
                    note="MACROSP_b/c: Holm within MACROSP_NB or MACROSP_INT, COVID targets excluded")
        for hid in ("H-MACROSP-28", "H-MACROSP-33"):
            rec(hid, "clean_holdout", "inconclusive", {"note": "no holdout panel"}, data="data/research/macrosp/spatial_extras.json")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "diagnostics", "spatial", "evaluate"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(lambda m: print(m, flush=True))
    elif a.cmd == "diagnostics":
        r = diagnostics()
        print(json.dumps({k: r[k] for k in ("bvar", "scree")}, default=float)[:1500])
        print(json.dumps(r["vif"], default=float)[:1500])
    elif a.cmd == "spatial":
        r = spatial_extras()
        print(json.dumps(r, default=float)[:3000])
    else:
        r = evaluate(a.record)
        for seg in ("llm_in_sample", "clean_holdout"):
            for hid, c in r[seg].items():
                print(seg, hid, c.get("model"), c.get("bench"), round(c.get("ratio", float("nan")), 3), c.get("p_better_holm"), c["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
