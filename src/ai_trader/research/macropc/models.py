"""MACROPC models: hierarchical-clustering compression, PCA, the expanding-window engine (HAR-RV baseline, the primary OLS HAR
+ 3 PCA factors and the arms: ridge, PLS, a small gradient-boosted tree on HAR residuals, factor x xm interactions, PCA without
compression), QLIKE and the Diebold-Mariano HAC t; null panels (circular shifts, multivariate AAFT). Frozen at the premise."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from . import common as C
from . import data as D


# ============================================================================ compression and factors
def cluster(Z: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Average-linkage clustering of columns on 1 - |corr|, cut at 1 - CORR_CUT. Returns (representatives, labels, corr): one
    column per cluster, the member with the highest mean |corr| to its cluster-mates (first in column order on ties)."""
    p = Z.shape[1]
    if p == 1:
        return [0], np.array([1]), np.ones((1, 1))
    R = np.corrcoef(Z, rowvar=False)
    R = np.nan_to_num(R, nan=0.0)
    Dm = 1.0 - np.abs(R)
    np.fill_diagonal(Dm, 0.0)
    Dm = (Dm + Dm.T) / 2
    lab = fcluster(linkage(squareform(Dm, checks=False), method="average"), t=1.0 - C.CORR_CUT, criterion="distance")
    reps = []
    for c in sorted(set(lab), key=lambda c: int(np.where(lab == c)[0][0])):
        mem = np.where(lab == c)[0]
        if len(mem) == 1:
            reps.append(int(mem[0]))
            continue
        sc = [np.mean(np.abs(R[j, mem[mem != j]])) for j in mem]
        reps.append(int(mem[int(np.argmax(sc))]))
    return sorted(reps), lab, R


def vif(X: np.ndarray) -> np.ndarray:
    """Variance inflation factors of standardized columns (diag of the inverse correlation matrix; pinv)."""
    R = np.corrcoef(X, rowvar=False)
    return np.diag(np.linalg.pinv(R))


class MacroFit:
    """Fitted on the panel history known at one origin: kept columns (finite on >= 90 % of rows, sd > MIN_SD), complete rows,
    clustering, standardization and PCA (on representatives: 'pc3'; on every kept column: 'nocomp')."""

    def __init__(self, Zh: np.ndarray, k: int = C.N_FAC) -> None:
        fin = np.isfinite(Zh)
        keep = np.where((fin.mean(0) >= 0.9) & (np.nanstd(Zh, 0) > C.MIN_SD))[0]
        H = Zh[:, keep]
        H = H[np.all(np.isfinite(H), 1)]
        self.keep, self.n_hist = keep, len(H)
        sd = H.std(0)
        ok = sd > C.MIN_SD
        self.keep, H = keep[ok], H[:, ok]
        self.mu, self.sd = H.mean(0), H.std(0)
        S = (H - self.mu) / self.sd
        self.reps, self.labels, _ = cluster(S)
        self.k = min(k, len(self.reps))
        Sr = S[:, self.reps]
        _, sv, vt = np.linalg.svd(Sr - Sr.mean(0), full_matrices=False)
        self.W = vt[: self.k].T
        self.evr = (sv ** 2 / np.sum(sv ** 2))[: self.k]
        _, sv2, vt2 = np.linalg.svd(S - S.mean(0), full_matrices=False)
        self.W_all = vt2[: self.k].T

    def std(self, Zrows: np.ndarray) -> np.ndarray:
        return np.nan_to_num((Zrows[:, self.keep] - self.mu) / self.sd, nan=0.0)

    def pc3(self, Zrows: np.ndarray) -> np.ndarray:
        return self.std(Zrows)[:, self.reps] @ self.W

    def reps_std(self, Zrows: np.ndarray) -> np.ndarray:
        return self.std(Zrows)[:, self.reps]

    def nocomp(self, Zrows: np.ndarray) -> np.ndarray:
        return self.std(Zrows) @ self.W_all


# ============================================================================ losses and DM
def qlike(rv: np.ndarray, yhat: np.ndarray, s2: np.ndarray) -> np.ndarray:
    h = np.exp(yhat + 0.5 * s2)
    q = rv / h
    return q - np.log(q) - 1.0


def nw_t(d: np.ndarray, lag: int) -> tuple[float, float]:
    """(mean, HAC t) of d with a Bartlett kernel at `lag`."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return (float(np.mean(d)) if n else float("nan")), float("nan")
    e = d - d.mean()
    lrv = float(e @ e) / n
    for l in range(1, min(lag, n - 1) + 1):
        lrv += 2 * (1 - l / (lag + 1)) * float(e[l:] @ e[:-l]) / n
    if lrv <= 0:
        return float(d.mean()), float("nan")
    return float(d.mean()), float(d.mean() / np.sqrt(lrv / n))


# ============================================================================ model fits
def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return b, float(e @ e) / max(len(y) - X.shape[1], 1)


def fit_predict(kind: str, Xh: np.ndarray, y: np.ndarray, tr: np.ndarray, i: int, F: np.ndarray | None = None,
                seed: int = C.SEED) -> tuple[float, float]:
    """(yhat_i, s2) for one origin. Xh: HAR design (const, xw, xm, xq) for rows tr + [i]; F: macro features for the same rows
    (the last row is the origin's)."""
    Xt, xi = Xh[tr], Xh[i]
    yt = y[tr]
    if kind == "har":
        b, s2 = _ols(Xt, yt)
        return float(xi @ b), s2
    Ft, fi = F[:-1], F[-1]
    if kind in ("ols", "nocomp"):
        A, a = np.column_stack([Xt, Ft]), np.r_[xi, fi]
        b, s2 = _ols(A, yt)
        return float(a @ b), s2
    if kind == "inter":
        mc = Xt[:, 2].mean()
        A = np.column_stack([Xt, Ft, Ft * (Xt[:, 2:3] - mc)])
        a = np.r_[xi, fi, fi * (xi[2] - mc)]
        b, s2 = _ols(A, yt)
        return float(a @ b), s2
    p = Xt.shape[1] + Ft.shape[1]
    A, a = np.column_stack([Xt[:, 1:], Ft]), np.r_[xi[1:], fi]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "ridge":
            from sklearn.linear_model import RidgeCV

            mu, sd = A.mean(0), A.std(0)
            sd[sd < C.MIN_SD] = 1.0
            m = RidgeCV(alphas=C.RIDGE_ALPHAS).fit((A - mu) / sd, yt)
            e = yt - m.predict((A - mu) / sd)
            return float(m.predict(((a - mu) / sd)[None])[0]), float(e @ e) / max(len(yt) - p, 1)
        if kind == "pls":
            from sklearn.cross_decomposition import PLSRegression

            m = PLSRegression(n_components=min(C.PLS_K, A.shape[1]), scale=True).fit(A, yt)
            e = yt - m.predict(A).ravel()
            return float(m.predict(a[None]).ravel()[0]), float(e @ e) / max(len(yt) - p, 1)
        if kind == "gbt":
            from sklearn.ensemble import GradientBoostingRegressor

            b, _ = _ols(Xt, yt)
            r = yt - Xt @ b
            m = GradientBoostingRegressor(random_state=seed, **C.GBT).fit(A, r)
            e = r - m.predict(A)
            return float(xi @ b + m.predict(a[None])[0]), float(e @ e) / max(len(yt) - p, 1)
    raise ValueError(kind)


DESIGN = {"ols": "pc3", "inter": "pc3", "gbt": "pc3", "nocomp": "nocomp", "ridge": "reps", "pls": "reps"}


def oos_index(rows: pd.DataFrame, n_min: int = C.N_MIN) -> np.ndarray:
    return np.arange(n_min, len(rows))


def row_k(rows: pd.DataFrame, origins: list) -> np.ndarray:
    ix = {o: k for k, o in enumerate(origins)}
    return np.array([ix[m] for m in rows.month], dtype=int)


def designs(Z: np.ndarray, rk: np.ndarray, oos: np.ndarray, kinds=("pc3",)) -> dict:
    """Per origin i: {kind: F (i + 1 x k)} for BTC rows 0..i from the MacroFit on panel rows 0..rk[i] (known at origin i)."""
    out = {}
    for i in oos:
        mf = MacroFit(Z[: rk[i] + 1])
        Zr = Z[rk[: i + 1]]
        d = {}
        for k in kinds:
            d[k] = mf.pc3(Zr) if k == "pc3" else (mf.reps_std(Zr) if k == "reps" else mf.nocomp(Zr))
        d["_n_reps"] = len(mf.reps)
        out[int(i)] = d
    return out


def forecasts(rows: pd.DataFrame, oos: np.ndarray, kind: str, des: dict | None = None, y: np.ndarray | None = None) -> dict:
    """Expanding-window forecasts of rows[oos] (training = every earlier row): yhat, s2 arrays (NaN outside oos)."""
    Xh = D.har_X(rows)
    y = rows.y.to_numpy(float) if y is None else y
    n = len(rows)
    yh, s2 = np.full(n, np.nan), np.full(n, np.nan)
    for i in oos:
        tr = np.arange(i)
        F = None if kind == "har" else des[int(i)][DESIGN[kind]]
        yh[i], s2[i] = fit_predict(kind, Xh, y, tr, int(i), F)
    return {"yhat": yh, "s2": s2}


def seg_masks(rows: pd.DataFrame, oos: np.ndarray) -> dict:
    inn = np.zeros(len(rows), bool)
    inn[oos] = True
    era = rows.era.to_numpy()
    return {"pooled": inn & np.isin(era, list(C.ERAS)), **{e: inn & (era == e) for e in C.ERAS}, "HO": inn & (era == "HO")}


def dm_cells(rows: pd.DataFrame, oos: np.ndarray, base: dict, mod: dict, loss: str = "qlike", y: np.ndarray | None = None,
             rv: np.ndarray | None = None) -> dict:
    """d = loss(HAR) - loss(model) (positive: the model forecasts better); mean and HAC t per segment."""
    y = rows.y.to_numpy(float) if y is None else y
    rv = np.exp(y) if rv is None else rv
    if loss == "qlike":
        lb, lm = qlike(rv, base["yhat"], base["s2"]), qlike(rv, mod["yhat"], mod["s2"])
    else:
        lb, lm = (y - base["yhat"]) ** 2, (y - mod["yhat"]) ** 2
    d = lb - lm
    out = {}
    for s, m in seg_masks(rows, oos).items():
        mu, t = nw_t(d[m], C.NW_LAG_HO if s == "HO" else C.NW_LAG)
        out[s] = {"n": int(m.sum()), "d": mu, "t": t, "loss_har": float(np.nanmean(lb[m])) if m.any() else None,
                  "loss_model": float(np.nanmean(lm[m])) if m.any() else None}
    out["_d"] = d
    return out


def blocks_t(d: np.ndarray, mask: np.ndarray, L: int = C.LATER_N) -> list[float]:
    """HAC t over disjoint consecutive blocks of L months inside mask (later-read calibration)."""
    v = d[mask]
    return [nw_t(v[j: j + L], C.NW_LAG)[1] for j in range(0, len(v) - L + 1, L)]


# ============================================================================ verdict rules
def is_verdict(cells: dict, L: dict) -> str:
    p, ok_n = cells["pooled"], cells["pooled"]["n"] >= C.MIN_N["pooled"]
    era_bad = any(cells[e]["n"] >= C.MIN_N["era"] and C.finite(cells[e]["t"]) and cells[e]["t"] < L["era_contra"][e]
                  for e in C.ERAS)
    if ok_n and C.finite(p["t"]) and p["d"] > 0 and p["t"] > L["pass"] and not era_bad:
        return "supports"
    if ok_n and C.finite(p["t"]) and p["t"] < L["contra"]:
        return "contradicts"
    return "inconclusive"


def ho_verdict(cells: dict, L: dict, is_v: str) -> str:
    h = cells["HO"]
    if h["n"] < C.MIN_N["HO"] or not C.finite(h["t"]):
        return "inconclusive"
    if is_v == "supports" and h["d"] > 0 and h["t"] > L["ho_pass"]:
        return "supports"
    if h["t"] < L["ho_contra"]:
        return "contradicts"
    return "inconclusive"


# ============================================================================ null panels
def shift_panel(Z: np.ndarray, s: int, lo: int = 1) -> np.ndarray:
    """Rows lo.. circularly shifted by s (row 0 keeps its NaNs from the first differences)."""
    out = Z.copy()
    out[lo:] = np.roll(Z[lo:], s, axis=0)
    return out


def aaft_panel(Z: np.ndarray, rng: np.random.Generator, lo: int = 1) -> np.ndarray:
    """Multivariate AAFT on rows lo..: Gaussianize each column by rank, common random Fourier phases (cross-correlation kept),
    back to each column's own values by rank. Columns with NaN rows are left as they are."""
    X = Z[lo:].copy()
    n, p = X.shape
    ok = np.all(np.isfinite(X), 0)
    if not ok.all():
        raise ValueError("aaft_panel needs a complete panel below row lo")
    g = np.sort(rng.standard_normal((n, p)), axis=0)
    G = np.empty_like(X)
    rk = np.argsort(np.argsort(X, axis=0, kind="stable"), axis=0, kind="stable")
    for j in range(p):
        G[:, j] = g[rk[:, j], j]
    F = np.fft.rfft(G, axis=0)
    ph = rng.uniform(0, 2 * np.pi, F.shape[0])
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    S = np.fft.irfft(F * np.exp(1j * ph)[:, None], n=n, axis=0)
    out = X.copy()
    for j in np.where(ok)[0]:
        srt = np.sort(X[:, j])
        out[np.argsort(S[:, j], kind="stable"), j] = srt
    Zo = Z.copy()
    Zo[lo:] = out
    return Zo
