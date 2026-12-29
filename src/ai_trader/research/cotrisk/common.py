"""COTRISK common layer (block COTR, registered f54827f): paths, segments, panel inference (within OLS with Driscoll-Kraay,
double-clustered and per-date holdout tests), Newey-West, Holm, DeLong, QLIKE.

Everything here is pure numpy / pandas and is unit-tested offline (tests/test_cotrisk.py). Outputs go to
data/research/cotrisk only (guard refuses the lake and the options history).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "cotrisk"
COTX = ROOT / "data" / "research" / "cotx"
SEED = 20261229
CUT = pd.Timestamp("2026-07-01")
DATA_END = pd.Timestamp("2026-12-22")
H = 20                          # target sessions (4 weeks)
DK_LAG = 4
K_COTR = 30                     # declared COTRISK cell count (block header)
STALE_DAYS = 112                # 16 weeks
SUBPERIODS = (("2000-08", 2000, 2008), ("2009-17", 2009, 2017), ("2018-26H1", 2018, 2026))
CLASS_IDS = {"energy": "H-COTR-1-EN", "metals": "H-COTR-1-ME", "grains": "H-COTR-1-GR", "softs_livestock": "H-COTR-1-SL",
             "equity": "H-COTR-1-EQ", "rates": "H-COTR-1-RT", "fx": "H-COTR-1-CU"}
SECONDARIES = ("H-COTR-1o", "H-COTR-1a", "H-COTR-2", "H-COTR-3", "H-COTR-4")
# V11 market name -> COTX ticker (27 V11 markets with a COT code; YM is not in V11, BTC excluded)
V11_COT = {"6A": "6A=F", "6B": "6B=F", "6C": "6C=F", "6E": "6E=F", "6J": "6J=F", "6S": "6S=F", "DX": "DX=F", "BRN": "BZ=F",
           "CL": "CL=F", "NG": "NG=F", "GC": "GC=F", "HG": "HG=F", "PL": "PL=F", "SI": "SI=F", "ZC": "ZC=F", "ZS": "ZS=F",
           "ZW": "ZW=F", "KC": "KC=F", "SB": "SB=F", "LE": "LE=F", "ES": "ES=F", "NQ": "NQ=F", "RTY": "RTY=F", "ZT": "ZT=F",
           "ZF": "ZF=F", "ZN": "ZN=F", "ZB": "ZB=F"}


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s:
        raise PermissionError(f"refusing to write {p}")
    return Path(p)


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return guard(OUT / name)


# ====================================================================== panel OLS
def within(df: pd.DataFrame, cols: list[str], fe: str) -> pd.DataFrame:
    """Demean `cols` within groups `fe`."""
    g = df.groupby(fe, sort=False)[cols]
    return df[cols] - g.transform("mean")


def nw_lr(h: np.ndarray, lag: int) -> np.ndarray:
    """Bartlett long-run covariance of the rows of h (T x k), lags by row position."""
    h = np.asarray(h, float)
    if h.ndim == 1:
        h = h[:, None]
    S = h.T @ h
    for l in range(1, lag + 1):
        if l >= len(h):
            break
        w = 1.0 - l / (lag + 1.0)
        G = h[l:].T @ h[:-l]
        S += w * (G + G.T)
    return S


def ols_within(df: pd.DataFrame, y: str, xs: list[str], fe: str, time: str, unit: str | None = None, lag: int = DK_LAG) -> dict:
    """Pooled OLS after the within transformation of `fe`; Driscoll-Kraay SEs (time = `time`, Bartlett `lag` over the sorted
    unique time values) and, if `unit` is given, double-clustered (time, unit) SEs. Returns beta, se_dk, t_dk, p one-sided
    (beta > 0), se_2c, n, T and the residuals (index of df)."""
    d = df[[y, *xs, fe, time] + ([unit] if unit else [])].dropna()
    W = within(d, [y, *xs], fe)
    Y = W[y].to_numpy(float)
    X = W[xs].to_numpy(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ Y
    e = Y - X @ b
    sc = X * e[:, None]
    tcode, tu = pd.factorize(d[time], sort=True)
    Ht = np.zeros((len(tu), X.shape[1]))
    np.add.at(Ht, tcode, sc)
    V_dk = XtX_inv @ nw_lr(Ht, lag) @ XtX_inv
    se_dk = np.sqrt(np.maximum(np.diag(V_dk), 0))
    res = {"beta": dict(zip(xs, b.tolist())), "se_dk": dict(zip(xs, se_dk.tolist())), "n": int(len(d)), "T": int(len(tu)),
           "resid": pd.Series(e, index=d.index), "_X": X, "_e": e}
    res["t_dk"] = {k: (res["beta"][k] / res["se_dk"][k] if res["se_dk"][k] > 0 else float("nan")) for k in xs}
    res["p_gt0"] = {k: float(stats.norm.sf(v)) for k, v in res["t_dk"].items()}
    res["p_lt0"] = {k: float(stats.norm.cdf(v)) for k, v in res["t_dk"].items()}
    if unit:
        ucode, uu = pd.factorize(d[unit], sort=True)
        Hu = np.zeros((len(uu), X.shape[1]))
        np.add.at(Hu, ucode, sc)
        V2 = XtX_inv @ (Ht.T @ Ht + Hu.T @ Hu - sc.T @ sc) @ XtX_inv
        se2 = np.sqrt(np.maximum(np.diag(V2), 0))
        res["se_2c"] = dict(zip(xs, se2.tolist()))
        res["t_2c"] = {k: res["beta"][k] / res["se_2c"][k] if res["se_2c"][k] > 0 else float("nan") for k in xs}
    # partial r of the first regressor and its standardised beta (per within-sd of x)
    x0 = X[:, 0]
    Xo = X[:, 1:]
    if Xo.shape[1]:
        bx = np.linalg.lstsq(Xo, x0, rcond=None)[0]
        by = np.linalg.lstsq(Xo, Y, rcond=None)[0]
        rx, ry = x0 - Xo @ bx, Y - Xo @ by
    else:
        rx, ry = x0, Y
    res["partial_r"] = float(np.corrcoef(rx, ry)[0, 1])
    res["beta_std"] = float(b[0] * np.std(x0))
    return res


def fe_fit(df: pd.DataFrame, y: str, xs: list[str], fe: str) -> tuple[np.ndarray, pd.Series]:
    """OLS with fixed effects: (beta, FE per cell)."""
    d = df[[y, *xs, fe]].dropna()
    W = within(d, [y, *xs], fe)
    b = np.linalg.lstsq(W[xs].to_numpy(float), W[y].to_numpy(float), rcond=None)[0]
    m = d.groupby(fe)[[y, *xs]].mean()
    fe_v = m[y] - m[xs].to_numpy(float) @ b
    return b, fe_v


def fe_predict(df: pd.DataFrame, xs: list[str], fe: str, b: np.ndarray, fe_v: pd.Series) -> pd.Series:
    a = df[fe].map(fe_v).fillna(float(fe_v.mean()))
    return a + df[xs].to_numpy(float) @ b


def t_p_one_sided(mean: float, se: float, dof: int, greater: bool = True) -> float:
    if not (se > 0) or dof < 1:
        return float("nan")
    t = mean / se
    return float(stats.t.sf(t, dof) if greater else stats.t.cdf(t, dof))


def nw_mean(x: np.ndarray, lag: int = DK_LAG) -> tuple[float, float]:
    """Mean and Newey-West SE of a series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    m = float(x.mean())
    S = nw_lr((x - m)[:, None], min(lag, n - 1))[0, 0] / n
    return m, float(math.sqrt(max(S, 0) / n))


def per_date_slope(df: pd.DataFrame, resid: str, x: str, date: str, min_n: int = 5, lag: int = DK_LAG) -> dict:
    """Holdout test: per-date cross-sectional slope of resid on x; mean slope with NW SE (lag) and t(T-1) one-sided p."""
    sl = []
    for _d, g in df[[resid, x, date]].dropna().groupby(date):
        if len(g) < min_n:
            continue
        xv = g[x].to_numpy(float)
        if np.std(xv) == 0:
            continue
        sl.append(float(np.cov(g[resid].to_numpy(float), xv, ddof=0)[0, 1] / np.var(xv)))
    sl = np.array(sl)
    m, se = nw_mean(sl, lag)
    T = len(sl)
    return {"mean_slope": m, "se_nw": se, "T": T, "t": (m / se if se and se > 0 else float("nan")),
            "p_gt0": t_p_one_sided(m, se, T - 1, True), "p_lt0": t_p_one_sided(m, se, T - 1, False)}


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, dates: np.ndarray, lag: int = DK_LAG, t_ref: bool = False) -> dict:
    """Diebold-Mariano on the per-date mean loss difference d = a - b (positive = b better); one-sided p(d > 0)."""
    s = pd.DataFrame({"d": np.asarray(loss_a, float) - np.asarray(loss_b, float), "t": dates}).dropna()
    per = s.groupby("t")["d"].mean().sort_index()
    m, se = nw_mean(per.to_numpy(), lag)
    T = len(per)
    if t_ref:
        p = t_p_one_sided(m, se, T - 1, True)
        pl = t_p_one_sided(m, se, T - 1, False)
    else:
        p = float(stats.norm.sf(m / se)) if se > 0 else float("nan")
        pl = float(stats.norm.cdf(m / se)) if se > 0 else float("nan")
    return {"mean_diff": m, "se_nw": se, "T": T, "t": (m / se if se > 0 else float("nan")), "p_gt0": p, "p_lt0": pl, "_series": per}


def qlike(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    r = np.asarray(x, float) / np.asarray(h, float)
    return r - np.log(r) - 1.0


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = [k for k, v in p.items() if v is not None and np.isfinite(v)]
    order = sorted(keys, key=lambda k: p[k])
    m = len(order)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = float(run)
    return out


def seg_verdict(est: float, p_gt0: float, p_lt0: float, alpha: float = 0.05, sign: int = 1) -> str:
    """Segment verdict for a one-sided claim (sign +1: est > 0 is the claim; -1: est < 0)."""
    if not np.isfinite(est):
        return "inconclusive"
    pc, pr = (p_gt0, p_lt0) if sign > 0 else (p_lt0, p_gt0)
    if sign * est > 0 and pc < alpha:
        return "supports"
    if sign * est < 0 and pr < alpha:
        return "contradicts"
    return "inconclusive"


def combine(is_v: str, ho_v: str, ho_est: float, sign: int = 1) -> str:
    if is_v == "supports" and ho_v == "supports":
        return "supports"
    if is_v == "contradicts" and np.isfinite(ho_est) and sign * ho_est < 0:
        return "contradicts"
    return "inconclusive"


# ====================================================================== AUC / DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x)


def delong(y: np.ndarray, s1: np.ndarray, s0: np.ndarray) -> dict:
    """DeLong paired test of AUC(s1) - AUC(s0) for labels y (bool); one-sided p(diff > 0)."""
    y = np.asarray(y, bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    m, n = len(pos), len(neg)
    aucs, V10, V01 = [], [], []
    for s in (s1, s0):
        s = np.asarray(s, float)
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        V10.append((tz[:m] - tx) / n)
        V01.append(1.0 - (tz[m:] - ty) / m)
    S10, S01 = np.cov(np.vstack(V10)), np.cov(np.vstack(V01))
    S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    d = aucs[0] - aucs[1]
    z = d / math.sqrt(var) if var > 0 else float("nan")
    return {"auc1": float(aucs[0]), "auc0": float(aucs[1]), "diff": float(d), "se": float(math.sqrt(max(var, 0))), "z": float(z),
            "p_gt0": float(stats.norm.sf(z)) if np.isfinite(z) else float("nan"), "p_lt0": float(stats.norm.cdf(z)) if np.isfinite(z) else float("nan")}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sb_idx(n: int, reps: int, block: float, seed: int) -> np.ndarray:
    """Stationary bootstrap index matrix (reps x n)."""
    rng = np.random.default_rng(seed)
    p = 1.0 / block
    out = np.empty((reps, n), dtype=np.int64)
    for r in range(reps):
        i = rng.integers(n)
        for t in range(n):
            if t > 0 and rng.random() < p:
                i = rng.integers(n)
            elif t > 0:
                i = (i + 1) % n
            out[r, t] = i
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return None
    return x
