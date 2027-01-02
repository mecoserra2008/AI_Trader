"""OSA-FUNDBR-TAIL / OSA-ABSORB-TAIL run (frozen at the premise commit; RB-1 gate on premise.json, code pins and the panel sha).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fragil.run

Primary per id: the purged monthly walk-forward of HAR-RS vs HAR-RS + X (X = B_f for OSA-FUNDBR-TAIL, AR1 for OSA-ABSORB-TAIL) on
the premise's panel; d = QLIKE(HAR) - QLIKE(HAR + X); DM HAC t (Bartlett lag 24) against the premise's registered lines.
Arms (no verdict weight; lines from the circular-shift family of each arm's own regressor): p10 breadth, Binance-funding breadth,
AR3, cross-asset AR1 (cotx futures), the cluster count, both primaries jointly (bf + ar1, lines from paired shifts), the squared
error of log RS- as the loss, and a logistic for P(basket 72 h log return < -2 sigma_HAR) (log loss, lines from every 3rd shift).
Checks: Ljung-Box (lags 9, 27) on OOS log errors, ADF + KPSS / skew / kurtosis of d, the IS-end fit's HAC t of X, residual
Student-t df / Jarque-Bera / Breusch-Pagan.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from scipy import stats

from . import common as C
from . import data as D
from . import models as M

ARMS = ("bf10", "bf_bn", "ar3", "xar1", "nclus")


def _plain(c: dict, j: int = 0) -> dict:
    return {s: {"n": v["n"], "d": float(v["d"][j]), "t": float(v["t"][j])} for s, v in c.items()}


def primary(F, mask, xcol: str, L: dict) -> dict:
    tt, y, rv, Xh = M.design(F, mask)
    x = F[xcol].to_numpy().astype(float)[mask]
    w = M.walk(tt, y, Xh, x[:, None])
    Dm = M.loss_diff(rv, w)
    oos = np.isfinite(w["yb"])
    sm = M.seg_masks(tt, oos)
    c = _plain(M.cells(Dm, sm))
    lb = M.qlike(rv, w["yb"], w["sb"])
    la = M.qlike(rv, w["ya"][:, 0], w["sa"][:, 0])
    for s, m in sm.items():
        c[s]["qlike_har"] = float(np.nanmean(lb[m]))
        c[s]["qlike_x"] = float(np.nanmean(la[m]))
        c[s]["rel"] = c[s]["qlike_x"] / c[s]["qlike_har"] - 1
    iv = M.is_verdict(c, L)
    hv = M.ho_verdict(c, L, iv)
    # checks
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.stattools import jarque_bera
    from statsmodels.tsa.stattools import adfuller, kpss
    import statsmodels.api as sm_

    pm = sm["pooled"]
    chk = {}
    for name, yh in (("har", w["yb"]), ("x", w["ya"][:, 0])):
        e = (y - yh)[pm]
        lbx = acorr_ljungbox(e, lags=[9, 27], return_df=True)
        chk[f"ljung_box_{name}"] = {str(int(k)): float(p) for k, p in zip(lbx.index, lbx.lb_pvalue, strict=True)}
    d = Dm[:, 0][pm]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chk["d"] = {"adf_p": float(adfuller(d[::3], autolag="AIC")[1]), "kpss_p": float(kpss(d[::3], regression="c", nlags="auto")[1]),
                    "skew": float(stats.skew(d)), "kurtosis": float(stats.kurtosis(d)), "share_positive": float(np.mean(d > 0))}
    isend = (tt + C.HORIZON_H * C.H1 <= C.CUT) & (tt >= C.TRAIN_FROM)
    A = np.column_stack([Xh[isend], x[isend]])
    fit = sm_.OLS(y[isend], A).fit(cov_type="HAC", cov_kwds={"maxlags": C.NW_LAG})
    e = fit.resid
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df_t = stats.t.fit(e)[0]
    chk["is_end_fit"] = {"n": int(isend.sum()), "names": ["const", *D.HAR_COLS, xcol], "coef": fit.params.tolist(), "hac_t": fit.tvalues.tolist(),
                         "r2": float(fit.rsquared), "student_t_df": float(df_t), "jarque_bera_p": float(jarque_bera(e)[1]),
                         "breusch_pagan_p": float(het_breuschpagan(e, A)[1])}
    # MSE-of-log arm on the same forecasts
    mse = ((y - w["yb"]) ** 2 - (y - w["ya"][:, 0]) ** 2)
    cm = _plain(M.cells(mse[:, None], sm))
    return {"cells": c, "verdict": {"IS": iv, "HO": hv}, "p_IS": M.p_cal(c["pooled"]["t"], L["pass"]),
            "p_HO": M.p_cal(c["HO"]["t"], L["ho_pass"]), "checks": chk, "mse_arm": cm,
            "_d": Dm[:, 0], "_t": tt, "_sm": sm}


def arm(F, mask, xcols: tuple, loss: str = "qlike") -> dict:
    """An arm with its own shift-family lines (one or two regressors; two -> the same shift applied to both)."""
    tt, y, rv, Xh = M.design(F, mask)
    xs = [F[c].to_numpy().astype(float)[mask] for c in xcols]
    ok = np.all([np.isfinite(x) for x in xs], axis=0)
    if len(xs) == 1:
        x = np.where(ok, xs[0], np.nanmean(xs[0]))
        w = M.walk(tt, y, Xh, x[:, None])
        Dm = M.loss_diff(rv, w)
        sm = M.seg_masks(tt, np.isfinite(w["yb"]))
        c = _plain(M.cells(Dm, sm))
        Wn = M.shift_worlds(x, M.shifts(len(x)))
        wn = M.walk(tt, y, Xh, Wn)
        cn = M.cells(M.loss_diff(rv, wn), sm)
    else:
        X2 = np.column_stack([np.where(np.isfinite(x), x, np.nanmean(x)) for x in xs])
        c, cn = _two(tt, y, rv, Xh, X2)
    L = M.lines({"shift": cn})
    return {"cols": list(xcols), "cells": c, "lines": {k: v for k, v in L.items() if k != "by_family"}, "verdict_like": {"IS": M.is_verdict(c, L), "HO": M.ho_verdict(c, L, M.is_verdict(c, L))},
            "n_missing_filled": int((~ok).sum())}


def _two(tt, y, rv, Xh, X2) -> tuple[dict, dict]:
    """HAR + two regressors (direct OLS per origin) for the real pair and its paired circular shifts."""
    def run(X):
        n = len(tt)
        yb, sb, ya, sa = (np.full(n, np.nan) for _ in range(4))
        org = M.month_starts(C.OOS_FROM, int(tt.max()) + 1)
        for k, O in enumerate(org):
            O2 = org[k + 1] if k + 1 < len(org) else int(tt.max()) + 1
            tr = (tt >= C.TRAIN_FROM) & (tt + C.HORIZON_H * C.H1 <= O)
            te = (tt >= O) & (tt < O2)
            if tr.sum() < C.N_MIN or not te.any():
                continue
            for A, yo, so in ((Xh, yb, sb), (np.column_stack([Xh, X]), ya, sa)):
                b = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
                e = y[tr] - A[tr] @ b
                yo[te] = A[te] @ b
                so[te] = e @ e / (tr.sum() - A.shape[1])
        return {"yb": yb, "sb": sb, "ya": ya[:, None], "sa": sa[:, None]}

    w = run(X2)
    sm = M.seg_masks(tt, np.isfinite(w["yb"]))
    c = _plain(M.cells(M.loss_diff(rv, w), sm))
    Ds = []
    for s in M.shifts(len(tt))[::2]:
        ws = run(np.roll(X2, s, axis=0))
        Ds.append(M.loss_diff(rv, ws)[:, 0])
    return c, M.cells(np.column_stack(Ds), sm)


def logistic_arm(F, mask, xcol: str) -> dict:
    """P(basket 72 h log return < -2 sigma), sigma = sqrt(2 x HAR's RS- forecast); logistic on [HAR terms] vs [HAR terms, X];
    d = logloss(base) - logloss(with X); lines from every 3rd circular shift of X."""
    from sklearn.linear_model import LogisticRegression

    tt, y, rv, Xh = M.design(F, mask)
    x = F[xcol].to_numpy().astype(float)[mask]
    w = M.walk(tt, y, Xh, None)
    ret = F["ret_next"].to_numpy().astype(float)[mask]
    ev = (ret < -2 * np.sqrt(2 * np.exp(w["yb"] + 0.5 * w["sb"]))).astype(float)
    org = w["origins"]
    end = int(tt.max()) + 1

    def ll(Xa):
        out = np.full(len(tt), np.nan)
        for k, O in enumerate(org):
            O2 = org[k + 1] if k + 1 < len(org) else end
            tr =(tt >= C.TRAIN_FROM) & (tt + C.HORIZON_H * C.H1 <= O)
            te = (tt >= O) & (tt < O2) & np.isfinite(w["yb"])
            # event labels exist only where HAR's forecast exists (rows after the first origin): train on those rows
            trl = tr & np.isfinite(w["yb"])
            if trl.sum() < 200 or ev[trl].sum() < 5 or not te.any():
                continue
            mu, sd = Xa[trl].mean(0), Xa[trl].std(0)
            sd[sd == 0] = 1
            m = LogisticRegression(C=1e4, max_iter=500).fit((Xa[trl] - mu) / sd, ev[trl])
            p = np.clip(m.predict_proba((Xa[te] - mu) / sd)[:, 1], 1e-6, 1 - 1e-6)
            out[te] = -(ev[te] * np.log(p) + (1 - ev[te]) * np.log(1 - p))
        return out

    base = ll(Xh[:, 1:])
    real = ll(np.column_stack([Xh[:, 1:], x]))
    sm = M.seg_masks(tt, np.isfinite(base) & np.isfinite(real))
    c = _plain(M.cells((base - real)[:, None], sm))
    Ds = []
    for s in M.shifts(len(x))[::3]:
        r2 = ll(np.column_stack([Xh[:, 1:], np.roll(x, s)]))
        Ds.append(base - r2)
    Dn = np.column_stack(Ds)
    cn = M.cells(np.where(np.isfinite(Dn), Dn, 0.0), sm)
    L = M.lines({"shift": cn})
    return {"cells": c, "events_oos": int(np.nansum(ev[sm["pooled"] | sm["HO"]])), "lines": {k: v for k, v in L.items() if k != "by_family"},
            "verdict_like": {"IS": M.is_verdict(c, L)}}


def main() -> dict:
    pr = C.gate()
    F = pl.read_parquet(C.OUT / "panel.parquet")
    mask = D.rows_mask(F)
    res = {"version": C.VERSION, "premise_sha": pr.get("panel_sha"), "rows": int(mask.sum())}
    prim = {}
    for hid, xcol in C.XCOL.items():
        L = pr["cd"][hid]["lines"]
        r = primary(F, mask, xcol, L)
        prim[hid] = r
        res[hid] = {k: v for k, v in r.items() if not k.startswith("_")} | {"lines": L}
        C.log(hid, r["verdict"], {s: (round(v["d"], 5), round(v["t"], 2)) for s, v in r["cells"].items()})
    ps = [prim[h]["p_IS"] for h in C.XCOL]
    from ai_trader.research.relgap.common import holm, sidak

    hm = holm({h: (p if p is not None else 1.0) for h, p in zip(C.XCOL, ps, strict=True)})
    fam = pr["b"]["ledger_family"]
    nf, npg = C.n_trials(fam), C.n_trials("PROGRAM")
    res["multiplicity"] = {"holm": hm, "n_trials": {fam: nf, "PROGRAM": npg},
                           "sidak": {h: {fam: sidak(p or 1.0, nf), "PROGRAM": sidak(p or 1.0, npg)} for h, p in zip(C.XCOL, ps, strict=True)}}
    res["arms"] = {}
    for a in ARMS:
        res["arms"][a] = arm(F, mask, (a,))
        C.log("arm", a, res["arms"][a]["cells"]["pooled"], res["arms"][a]["lines"]["pass"])
    res["arms"]["joint_bf_ar1"] = arm(F, mask, ("bf", "ar1"))
    C.log("arm joint", res["arms"]["joint_bf_ar1"]["cells"]["pooled"])
    for hid, xcol in C.XCOL.items():
        res["arms"][f"logistic_{xcol}"] = logistic_arm(F, mask, xcol)
        C.log("arm logistic", xcol, res["arms"][f"logistic_{xcol}"]["cells"]["pooled"])
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    main()
