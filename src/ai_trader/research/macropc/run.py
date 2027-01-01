"""OSA-MACROPCA-RV run (frozen at the premise commit; RB-1 gate on premise.json, code pins and input hashes).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.macropc.run

Primary: expanding-window OLS of next-month BTC log RV on HAR (xw, xm, xq) + 3 PCA factors of the cluster-compressed real-time
macro panel vs HAR alone; d = QLIKE(HAR) - QLIKE(model); DM HAC t (Bartlett lag 3; HO lag 1) against the premise's lines.
Arms (no verdict weight, lines from every 4th circular shift): factor x xm interactions, PCA without compression, ridge and PLS on
the representatives, a small gradient-boosted tree on HAR residuals, the MSE loss on log RV, file values for the four revised
series, hourly bn1h RV (2021-04 ..). Residual checks: Ljung-Box on OOS errors, Student-t / Jarque-Bera / Breusch-Pagan on the
IS-end fit, NW t of the factor coefficients, ADF + KPSS of the loss differential.
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
from scipy import stats

from . import common as C
from . import data as D
from . import models as M


def _cells(c: dict) -> dict:
    return {k: v for k, v in c.items() if not k.startswith("_")}


def resid_checks(rows, oos, base, prim, d, P) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
    from statsmodels.stats.stattools import jarque_bera

    y = rows.y.to_numpy(float)
    m = M.seg_masks(rows, oos)["pooled"]
    out = {}
    for name, f in (("har", base), ("primary", prim)):
        e = (y - f["yhat"])[m]
        lb = acorr_ljungbox(e, lags=list(C.LB_LAGS), return_df=True)
        out[f"ljung_box_{name}"] = {str(int(k)): float(p) for k, p in zip(lb.index, lb.lb_pvalue, strict=True)}
    # the fit at the IS-end origin (training = every row with target month < 2026-07)
    i = int(np.where(rows.month.astype(str) >= C.CUT)[0][0])
    rk = M.row_k(rows, P["origins"])
    mf = M.MacroFit(P["Z"][: rk[i] + 1])
    F = mf.pc3(P["Z"][rk[:i]])
    X = np.column_stack([D.har_X(rows.iloc[:i]), F])
    yt = y[:i]
    b = np.linalg.lstsq(X, yt, rcond=None)[0]
    e = yt - X @ b
    import statsmodels.api as sm

    nw = sm.OLS(yt, X).fit(cov_type="HAC", cov_kwds={"maxlags": C.NW_LAG})
    df_t, _, sc_t = stats.t.fit(e)
    jb = jarque_bera(e)
    bp = het_breuschpagan(e, X)
    out["is_end_fit"] = {"n": int(i), "coef": b.tolist(), "names": ["const", "xw", "xm", "xq", "PC1", "PC2", "PC3"][: X.shape[1]],
                         "nw_t": nw.tvalues.tolist(), "r2": float(1 - e @ e / np.sum((yt - yt.mean()) ** 2)),
                         "student_t_df": float(df_t), "jarque_bera_p": float(jb[1]), "breusch_pagan_p": float(bp[1]),
                         "pca_evr": mf.evr.tolist(), "n_reps": len(mf.reps)}
    dd = d[m]
    out["loss_diff_stationarity"] = D.stationarity(dd)
    return out


def main_run() -> dict:
    pr = C.gate()
    L = pr["d"]["lines"]
    AL = pr["d"]["arm_lines"]
    src = D.Sources(alfred=True)
    P = D.panel(src)
    if P["choice"] != pr["b"]["choice"]:
        raise SystemExit("MACROPC: transform choice differs from the premise (RB-1)")
    bn = D.bn_hourly()
    daily = D.btc_daily(bn=bn)
    rows = D.monthly_rows(D.daily_sq(daily))
    oos, rk = M.oos_index(rows), M.row_k(rows, P["origins"])
    des = M.designs(P["Z"], rk, oos, ("pc3", "reps", "nocomp"))
    base = M.forecasts(rows, oos, "har")
    prim = M.forecasts(rows, oos, "ols", des)
    c = M.dm_cells(rows, oos, base, prim)
    v_is = M.is_verdict(c, L)
    v_ho = M.ho_verdict(c, L, v_is)
    out = {"verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "lines": L, "cells": _cells(c),
           "p_decisive_IS": C.p_cal(c["pooled"]["t"], L["pass"]), "p_decisive_HO": C.p_cal(c["HO"]["t"], L["ho_pass"]),
           "months": {"first_oos": str(rows.month.iloc[oos[0]]), "last": str(rows.month.iloc[-1])}}
    arms = {}
    for k in ("inter", "nocomp", "ridge", "pls", "gbt"):
        ck = M.dm_cells(rows, oos, base, M.forecasts(rows, oos, k, des))
        arms[k] = {"cells": _cells(ck), "lines_pooled": {"pass": AL[k]["pooled"]["pass"], "contra": AL[k]["pooled"]["contra"]},
                   "beyond_pass": bool(ck["pooled"]["d"] > 0 and ck["pooled"]["t"] > AL[k]["pooled"]["pass"])}
    cm = M.dm_cells(rows, oos, base, prim, loss="mse")
    Lm = pr["d"]["detail"]["mse_pooled"]
    arms["mse_logrv"] = {"cells": _cells(cm), "lines_pooled": {"pass": Lm["pass"], "contra": Lm["contra"]}}
    Pf = D.panel(D.Sources(alfred=False), choice=P["choice"])
    desf = M.designs(Pf["Z"], rk, oos, ("pc3",))
    arms["file_values"] = {"cells": _cells(M.dm_cells(rows, oos, base, M.forecasts(rows, oos, "ols", desf))),
                           "lines_pooled": {"pass": L["pass"], "contra": L["contra"]}}
    dvh = {k: v for k, v in D.hourly_daily_rv(bn).items() if k >= date(2021, 1, 1)}
    rows_h = D.monthly_rows(dvh, lo="2021-04-01")
    oos_h, rk_h = M.oos_index(rows_h), M.row_k(rows_h, P["origins"])
    dh = M.designs(P["Z"], rk_h, oos_h, ("pc3",))
    bh = M.forecasts(rows_h, oos_h, "har")
    ch = M.dm_cells(rows_h, oos_h, bh, M.forecasts(rows_h, oos_h, "ols", dh))
    arms["hourly_rv"] = {"cells": _cells(ch), "lines_E2": {"pass": AL["hourly"]["E2"]["pass"], "contra": AL["hourly"]["E2"]["contra"]},
                         "first_oos": str(rows_h.month.iloc[oos_h[0]])}
    out["arms"] = arms
    out["residual_checks"] = resid_checks(rows, oos, base, prim, c["_d"], P)
    out["per_month"] = [{"month": str(rows.month.iloc[i]), "era": rows.era.iloc[i], "y": float(rows.y.iloc[i]),
                         "har": float(base["yhat"][i]), "primary": float(prim["yhat"][i]), "d": float(c["_d"][i])} for i in oos]
    C.save("res.json", out)
    return out


def multiplicity(res: dict) -> dict:
    from ai_trader.research import ledger as LG

    root = C.ledger_root()
    nf, npg = LG.n_trials("FORECAST", root=root), LG.n_trials("PROGRAM", root=root)
    p = res["p_decisive_IS"]
    out = {"n_trials": {"FORECAST": nf, "PROGRAM": npg}, "holm_programme": C.holm({"OSA-MACROPCA-RV": p}),
           "sidak_family": C.sidak(p, nf), "sidak_program": C.sidak(p, npg)}
    C.save("res_multiplicity.json", out)
    return out


def main(argv: list[str]) -> int:
    r = main_run()
    m = multiplicity(r)
    C.log("verdict", r["verdict"], "pooled", r["cells"]["pooled"], "E1", r["cells"]["E1"], "E2", r["cells"]["E2"], "HO", r["cells"]["HO"])
    C.log("arms", {k: v["cells"]["pooled"] for k, v in r["arms"].items() if "pooled" in v["cells"]})
    C.log("multiplicity", m)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
