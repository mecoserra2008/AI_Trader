"""FRAGIL models (frozen at the premise commit): the purged monthly walk-forward of HAR-RS and HAR-RS + one regressor for many
candidate regressors at once (Frisch-Waugh: the augmented fit equals the base fit plus gamma x the regressor's residual on the HAR
design), QLIKE (macropc.models.qlike), vectorised Newey-West t, segments, the null families (circular shifts >= 1 year, AAFT
surrogates, i.i.d. shuffles, equal-accuracy pairs of two no-signal regressors, Forbes-Rigobon worlds), lines and verdict rules."""

from __future__ import annotations

import numpy as np

from . import common as C


# ============================================================================ origins and the walk
def month_starts(a: int, b: int) -> list[int]:
    from datetime import UTC, datetime

    d = datetime.fromtimestamp(a / 1000, UTC)
    y, m = d.year, d.month
    out = []
    while True:
        t = C.ms(y, m, 1)
        if t >= b:
            break
        if t >= a:
            out.append(t)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def design(F: dict, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(t, y, rv, Xh) on the rows in mask; Xh = [1, HAR terms]."""
    from . import data as D

    t = np.asarray(F["t"])[mask].astype(np.int64)
    y = np.asarray(F["y"], float)[mask]
    Xh = np.column_stack([np.ones(mask.sum())] + [np.asarray(F[c], float)[mask] for c in D.HAR_COLS])
    return t, y, np.exp(y), Xh


def walk(t: np.ndarray, y: np.ndarray, Xh: np.ndarray, X: np.ndarray | None, oos_from: int = C.OOS_FROM, end: int | None = None,
         train_from: int = C.TRAIN_FROM, n_min: int = C.N_MIN) -> dict:
    """Base (HAR) and augmented (HAR + each column of X) forecasts: yhat_b, s2_b (n,), yhat_a, s2_a (n, W); NaN outside OOS.
    Training at origin O: rows with t >= train_from and t + 72 h <= O (purged); forecasts for rows with O <= t < next origin."""
    n = len(t)
    W = 0 if X is None else X.shape[1]
    yb, sb = np.full(n, np.nan), np.full(n, np.nan)
    ya, sa = np.full((n, W), np.nan), np.full((n, W), np.nan)
    end = int(t.max()) + 1 if end is None else end
    org = month_starts(oos_from, end)
    for k, O in enumerate(org):
        O2 = org[k + 1] if k + 1 < len(org) else end
        tr = (t >= train_from) & (t + C.HORIZON_H * C.H1 <= O)
        te = (t >= O) & (t < O2)
        if tr.sum() < n_min or not te.any():
            continue
        A, ya_t = Xh[tr], y[tr]
        G = np.linalg.pinv(A)                                  # (p, ntr)
        bb = G @ ya_t
        e = ya_t - A @ bb
        rss = float(e @ e)
        p = A.shape[1]
        ntr = int(tr.sum())
        yb[te] = Xh[te] @ bb
        sb[te] = rss / (ntr - p)
        if W:
            Xt = X[tr]
            B = G @ Xt                                         # (p, W)
            Ex = Xt - A @ B
            sxx = np.einsum("ij,ij->j", Ex, Ex)
            sxx = np.where(sxx > 1e-12, sxx, np.nan)
            g = (Ex.T @ e) / sxx                               # (W,)
            xhat = Xh[te] @ B
            ya[te] = yb[te][:, None] + (X[te] - xhat) * g[None, :]
            sa[te] = ((rss - g * g * sxx) / (ntr - p - 1))[None, :]
    return {"yb": yb, "sb": sb, "ya": ya, "sa": sa, "origins": org}


def qlike(rv, yhat, s2):
    from ai_trader.research.macropc import models as MM

    return MM.qlike(rv, yhat, s2)


def loss_diff(rv: np.ndarray, w: dict) -> np.ndarray:
    """d = QLIKE(HAR) - QLIKE(HAR + X) per row and world (n, W): positive = the candidate forecasts better."""
    lb = qlike(rv, w["yb"], w["sb"])
    la = qlike(rv[:, None], w["ya"], w["sa"])
    return lb[:, None] - la


def nw_t_mat(D: np.ndarray, lag: int = C.NW_LAG) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise (mean, Bartlett HAC t) of D (rows = time, finite rows only per column are assumed aligned)."""
    D = np.asarray(D, float)
    if D.ndim == 1:
        D = D[:, None]
    n = D.shape[0]
    if n < 3:
        return np.full(D.shape[1], np.nan), np.full(D.shape[1], np.nan)
    m = D.mean(0)
    E = D - m
    lrv = np.einsum("ij,ij->j", E, E) / n
    for l in range(1, min(lag, n - 1) + 1):
        lrv = lrv + 2 * (1 - l / (lag + 1)) * np.einsum("ij,ij->j", E[l:], E[:-l]) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(lrv > 0, m / np.sqrt(lrv / n), np.nan)
    return m, t


def seg_masks(t: np.ndarray, oos: np.ndarray) -> dict:
    era = np.array([C.era_of(int(x)) or "" for x in t])
    inn = oos & (t + C.HORIZON_H * C.H1 <= C.BN_END)
    isok = inn & (t + C.HORIZON_H * C.H1 <= C.CUT)           # IS targets end by the cutoff (no IS row reads July 2026)
    return {"pooled": isok & np.isin(era, list(C.IS_ERAS)), **{e: isok & (era == e) for e in C.IS_ERAS}, "HO": inn & (era == "HO")}


def cells(D: np.ndarray, masks: dict, lag: int = C.NW_LAG) -> dict:
    """Per segment: n, mean d and t for each world (arrays)."""
    out = {}
    for s, m in masks.items():
        mu, tt = nw_t_mat(D[m], lag)
        out[s] = {"n": int(m.sum()), "d": mu, "t": tt}
    return out


# ============================================================================ null regressors
def shifts(n: int, min_rows: int = C.SHIFT_MIN_ROWS, step: int = C.SHIFT_STEP) -> list[int]:
    return list(range(min_rows, n - min_rows + 1, step))


def shift_worlds(x: np.ndarray, ss: list[int]) -> np.ndarray:
    return np.column_stack([np.roll(x, s) for s in ss])


def aaft_worlds(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Univariate AAFT surrogates (macropc.models.aaft_panel on one column, lo 0): the real distribution and autocorrelation."""
    from ai_trader.research.macropc import models as MM

    return np.column_stack([MM.aaft_panel(x[:, None], rng, lo=0)[:, 0] for _ in range(k)])


def shuffle_worlds(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return np.column_stack([rng.permutation(x) for _ in range(k)])


def eq_pairs(D: np.ndarray) -> np.ndarray:
    """Equal-accuracy pairs: d_a - d_b = QLIKE(HAR + x_b) - QLIKE(HAR + x_a) for disjoint pairs of no-signal worlds (equal expected
    loss by symmetry, the real loss dependence)."""
    k = D.shape[1] // 2
    return D[:, 0:2 * k:2] - D[:, 1:2 * k:2]


def planted(x_null: np.ndarray, u: np.ndarray, rho: float) -> np.ndarray:
    """x = rho z(u) + sqrt(1 - rho^2) z(x_null) per column (u: HAR residual of the target; power worlds only)."""
    zu = (u - u.mean()) / u.std()
    zx = (x_null - x_null.mean(0)) / x_null.std(0)
    return rho * zu[:, None] + np.sqrt(1 - rho * rho) * zx


# ============================================================================ lines and verdicts
def q(a, p):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, p)) if len(a) else float("nan")


def lines(fam_cells: dict) -> dict:
    """Widest q95 (pass) / q05 (contra) over the families per segment; era contradiction lines per era."""
    segs = ("pooled", *C.IS_ERAS, "HO")
    qq = {f: {s: (q(c[s]["t"], 0.95), q(c[s]["t"], 0.05)) for s in segs} for f, c in fam_cells.items()}
    L = {"pass": max(qq[f]["pooled"][0] for f in qq), "contra": min(qq[f]["pooled"][1] for f in qq),
         "era_contra": {e: min(qq[f][e][1] for f in qq) for e in C.IS_ERAS},
         "ho_pass": max(qq[f]["HO"][0] for f in qq), "ho_contra": min(qq[f]["HO"][1] for f in qq), "by_family": qq}
    return L


def is_verdict(c: dict, L: dict) -> str:
    p = c["pooled"]
    ok_n = p["n"] >= C.MIN_N["pooled"]
    era_bad = any(c[e]["n"] >= C.MIN_N["era"] and C.finite(c[e]["t"]) and c[e]["t"] < L["era_contra"][e] for e in C.IS_ERAS)
    if ok_n and C.finite(p["t"]) and p["d"] > 0 and p["t"] > L["pass"] and not era_bad:
        return "supports"
    if ok_n and C.finite(p["t"]) and p["t"] < L["contra"]:
        return "contradicts"
    return "inconclusive"


def ho_verdict(c: dict, L: dict, is_v: str) -> str:
    h = c["HO"]
    if h["n"] < C.MIN_N["HO"] or not C.finite(h["t"]):
        return "inconclusive"
    if is_v == "supports" and h["d"] > 0 and h["t"] > L["ho_pass"]:
        return "supports"
    if h["t"] < L["ho_contra"]:
        return "contradicts"
    return "inconclusive"


def world_cell(c: dict, j: int) -> dict:
    return {s: {"n": v["n"], "d": float(v["d"][j]), "t": float(v["t"][j])} for s, v in c.items()}


def rule_rates(c: dict, L: dict) -> dict:
    """Registered-rule outcome rates on a family's worlds (IS verdict; HO verdict given IS)."""
    W = len(c["pooled"]["t"])
    iv = [is_verdict(world_cell(c, j), L) for j in range(W)]
    hv = [ho_verdict(world_cell(c, j), L, "supports") for j in range(W)]
    return {"n": W, "is_sup": iv.count("supports") / W, "is_con": iv.count("contradicts") / W,
            "ho_sup_alone": hv.count("supports") / W, "ho_con": hv.count("contradicts") / W,
            "bare_sup": float(np.mean(c["pooled"]["t"] > 1.645)), "bare_con": float(np.mean(c["pooled"]["t"] < -1.645))}


def p_cal(t: float | None, line: float) -> float | None:
    from ai_trader.research.macropc import common as MC

    return MC.p_cal(t, line) if line and line > 0 else None
