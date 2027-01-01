"""TFFBTC run (frozen at the premise commit; refuses without the premise's all_pass, the code pins or the input hashes, RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name tffbtc -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffbtc.run [basis | cotr | all]

MEC-TFFBTC-BASIS: slope of zL (weekly change in leveraged money's net short / OI, vol-standardised) on zB (weekly change in the
CME annualised basis, vol-standardised) pooled IS and per period with the circular block bootstrap (block 6, 5,000 draws) and
the premise's studentized lines; HO with its lines. Arms (no verdict weight): asset managers' net long (zW), leveraged money's
net long (the sign mirror, a check), dealers; raw units; the yfinance spot leg throughout; the Bybit leg only (2020-04 ..);
roll pairs out; shutdown reports in; the ETF era (2024-01-11 ..); Spearman; Newey-West t; levels with ADF + KPSS and an
Engle-Granger test.
OSA-COTR-BTC: HAR-RS regression of log against-crowd semivariance over the next 28 UTC days on |z156| of asset managers'
net / OI (HAC lag 4) with the premise's lines; HO residual-slope test on the IS-fitted baseline with its lines. Arms:
leveraged money as the crowd (own lines); the with-crowd target; periods.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import stats as S

SEEDS = {"pooled": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5, "HO": 6}


def _idx(n_by: dict, off: int = 0) -> dict:
    return {k: S.cbb_index(n, C.BLOCK, C.N_BOOT, np.random.default_rng(C.SEED + 1000 + SEEDS[k] + off)) for k, n in n_by.items() if n >= 10}


def basis_cells(p: pd.DataFrame, lines: dict | None, ycol: str = "zL", xcol: str = "zB", off: int = 0) -> dict:
    I = p[p.seg.isin(list(C.PERIODS))].reset_index(drop=True)
    H = p[p.seg == "HO"].reset_index(drop=True)
    seg = I.seg.to_numpy()
    n_by = {"pooled": len(I), **{k: int((seg == k).sum()) for k in C.PERIODS}, "HO": len(H)}
    idx = _idx(n_by, off)
    y, x = I[ycol].to_numpy(float), I[xcol].to_numpy(float)
    cells = {"pooled": S.cell(x, y, idx=idx.get("pooled"), lines=(lines or {}).get("pooled"))}
    for k in C.PERIODS:
        m = seg == k
        cells[k] = S.cell(x[m], y[m], idx=idx.get(k), lines=(lines or {}).get(k)) if m.sum() >= 10 else {"n": int(m.sum()), "b": None}
    cells["HO"] = (S.cell(H[xcol].to_numpy(float), H[ycol].to_numpy(float), idx=idx.get("HO"), lines=(lines or {}).get("HO"))
                   if len(H) >= 10 else {"n": len(H), "b": None})
    for k, c in cells.items():
        if c.get("b") is not None:
            sub = I if k == "pooled" else (H if k == "HO" else I[seg == k])
            c["nw_t"] = S.nw_slope_t(sub[xcol].to_numpy(float), sub[ycol].to_numpy(float))
            c["spearman"] = float(pd.Series(sub[xcol].to_numpy(float)).corr(pd.Series(sub[ycol].to_numpy(float)), method="spearman"))
    return cells


def basis_verdicts(cells: dict) -> dict:
    v_is = S.is_verdict(cells)
    h = cells["HO"]
    ok = h.get("b") is not None and h["n"] >= C.MIN_N["HO"]
    v_ho = "supports" if (v_is == "supports" and ok and h.get("pass")) else ("contradicts" if ok and h.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def p_cal(t: float, line: float) -> float | None:
    return C.norm_sf(t * 1.645 / line) if C.finite(t) else None


def levels_arm(t: pd.DataFrame, bd) -> dict:
    from statsmodels.tsa.stattools import adfuller, coint, kpss

    lv = D.levels(t, bd)
    I = lv[lv.seg.isin(list(C.PERIODS))]
    out = {}
    for k in ("L", "W", "B"):
        a = I[k].to_numpy(float)
        out[k] = {"adf_p": float(adfuller(a, autolag="AIC")[1]), "kpss_p": float(kpss(a, regression="c", nlags="auto")[1])}
        out[k]["i1"] = bool(out[k]["adf_p"] > 0.05 and out[k]["kpss_p"] < 0.05)
    X = np.column_stack([np.ones(len(I)), I.B.to_numpy(float)])
    b, se = S.nw_ols(X, I.L.to_numpy(float), 8)
    out["levels_slope_L_on_B"] = {"n": len(I), "b": float(b[1]), "nw_t_lag8": float(b[1] / se[1])}
    out["engle_granger_L_B_p"] = float(coint(I.L.to_numpy(float), I.B.to_numpy(float))[1])
    out["note"] = "levels are reported only (spurious-regression guard: the registered test is in changes)"
    return out


def main_basis() -> dict:
    pr = C.gate()
    lines = pr["lines_basis"]
    t = D.tff_weekly()
    bd = D.basis_daily()
    p = D.weekly_pairs(t, bd)
    cells = basis_cells(p, lines)
    V = basis_verdicts(cells)
    arms = {}
    arms["asset_mgr_zW"] = basis_cells(p, lines, ycol="zW", off=10)
    arms["dealers_zD"] = basis_cells(p, lines, ycol="zD", off=20)
    pr_raw = p.copy()
    arms["raw_units_dL_dB"] = basis_cells(pr_raw, None, ycol="dL", xcol="dB", off=30)
    arms["yfinance_leg"] = basis_cells(D.weekly_pairs(t, bd, leg="yf"), lines, off=40)
    arms["bybit_leg_only"] = basis_cells(D.weekly_pairs(t, bd, leg="by"), lines, off=50)
    arms["roll_pairs_out"] = basis_cells(p[~p.roll].reset_index(drop=True), lines, off=60)
    arms["gap7_only"] = basis_cells(p[p.gap <= 9].reset_index(drop=True), lines, off=70)
    arms["shutdown_reports_in"] = basis_cells(D.weekly_pairs(D.tff_weekly(include_shutdown=True), bd), lines, off=80)
    etf = p[(p.report.astype(str) >= C.ETF_FROM) & (p.report.astype(str) < C.CUT)].reset_index(drop=True)
    idx = S.cbb_index(len(etf), C.BLOCK, C.N_BOOT, np.random.default_rng(C.SEED + 2000))
    arms["etf_era_2024_01_11_2026_06"] = S.cell(etf.zB.to_numpy(float), etf.zL.to_numpy(float), idx=idx, lines=lines["pooled"])
    arms["levels"] = levels_arm(t, bd)
    po = cells["pooled"]
    res = {"cells": cells, "verdict": V, "lines": lines, "arms": arms,
           "p_decisive_IS": p_cal(po.get("t"), lines["pooled"]["pass"]) if po.get("b") is not None else None,
           "n_pairs": {k: c.get("n") for k, c in cells.items()}, "premise_all_pass": pr["all_pass"]}
    C.save("res_basis.json", res)
    return res


def main_cotr() -> dict:
    pr = C.gate()
    t = D.tff_weekly()
    daily = D.btc_daily()
    out = {}
    for crowd, lk in (("W", "lines_cotr"), ("S", "lines_cotr_lev")):
        L = pr[lk]
        P = D.cotr_panel(t, daily, crowd=crowd)
        I, H = P[P.seg == "IS"].reset_index(drop=True), P[P.seg == "HO"].reset_index(drop=True)
        vi, vh = S.cotr_vars(I), S.cotr_vars(H)
        fi = S.cotr_fit(vi)
        fw = S.cotr_fit(vi, target="yw")
        ho = S.cotr_ho(vi, vh)
        per = {}
        for k in C.PERIODS:
            sub = I[I.period == k].reset_index(drop=True)
            per[k] = S.cotr_fit(S.cotr_vars(sub)) if len(sub) >= 40 else {"n": len(sub)}
        v_is = "supports" if (fi["beta_c"] > 0 and fi["t"] > L["IS"]["pass"]) else ("contradicts" if fi["t"] < L["IS"]["contra"] else "inconclusive")
        h_ok = ho.get("slope") is not None
        v_ho = ("supports" if (v_is == "supports" and h_ok and ho["t"] > L["HO"]["pass"]) else
                ("contradicts" if h_ok and ho["t"] < L["HO"]["contra"] else "inconclusive"))
        out[crowd] = {"IS": fi, "with_crowd_target_IS": fw, "HO": ho, "periods": per, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho},
                      "lines": L, "p_decisive_IS": p_cal(fi["t"], L["IS"]["pass"]),
                      "n": {"IS": len(I), "HO": len(H)}, "ho_window": [str(H.origin.min()) if len(H) else None, str(H.origin.max()) if len(H) else None],
                      "base_coef_is": ho.get("base_coef")}
    res = {"asset_mgr": out["W"], "lev_money_arm": out["S"], "verdict": out["W"]["verdict"], "premise_all_pass": pr["all_pass"]}
    C.save("res_cotr.json", res)
    return res


def multiplicity() -> dict:
    from ai_trader.research import ledger as LG

    b, c = C.load("res_basis.json"), C.load("res_cotr.json")
    p = {"MEC-TFFBTC-BASIS": b["p_decisive_IS"], "OSA-COTR-BTC": c["asset_mgr"]["p_decisive_IS"]}
    root = C.ledger_root()
    nt = {"FORECAST": LG.n_trials("FORECAST", root=root), "PROGRAM": LG.n_trials("PROGRAM", root=root)}
    res = {"p_decisive_IS": p, "holm_programme": C.holm({k: v for k, v in p.items() if v is not None}), "n_trials": nt,
           "sidak_family": {k: C.sidak(v, nt["FORECAST"]) for k, v in p.items()}, "sidak_program": {k: C.sidak(v, nt["PROGRAM"]) for k, v in p.items()}}
    C.save("res_multiplicity.json", res)
    return res


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["basis", "cotr", "mult"]
    for k in parts:
        C.log("run", k)
        if k == "basis":
            r = main_basis()
            C.log(r["verdict"], {s: (c.get("n"), c.get("b"), c.get("lb90"), c.get("ub90"), c.get("t")) for s, c in r["cells"].items()})
        elif k == "cotr":
            r = main_cotr()
            C.log(r["verdict"], r["asset_mgr"]["IS"], r["asset_mgr"]["HO"].get("t"))
        elif k == "mult":
            C.log(multiplicity())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
