"""TFFNQ run (frozen at the premise commit; refuses without the premise's all_pass, the code pins, the parent pins or the input
hashes, RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name tffnq -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffnq.run

MEC-TFF-AMTIE: OLS slope of y (13-week change of BTC_F's 63-day z-beta to NQ_F at the known date) on x (13-week change of
asset managers' long share of CME Bitcoin open interest), Bartlett HAC t (lag min(13, n // 3)), pooled IS and per period with the
premise's surrogate-calibrated lines; HO with its lines. Arms (no verdict weight): asset managers' net long share; leveraged
money's short share; asset managers' long share of Nasdaq mini OI (the equity-side placebo, NQ's own report grid); y on ES_F;
correlation instead of beta; raw-return beta; known date = report + 3 days with shutdown reports in; the two positioning steps
out (changes spanning a one-report |dA| > 0.20: the BITO launch 2021-11-02 and the 2024-09-17 drop); the ETF era; 13
non-overlapping quarterly phases; Spearman; levels with ADF + KPSS (spurious-regression trap, reported only).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import stats as S


def cells(p: pd.DataFrame, lines: dict | None, steps: list | None = None) -> dict:
    sg = D.segments(p)
    I, H = sg["IS"], sg["HO"]
    keep = ~D.spans_step(I, steps) if steps is not None else None
    out = S.is_cells(I.x.to_numpy(float), I.y.to_numpy(float), I.seg.to_numpy(), lines, keep=keep)
    out["HO"] = S.hac_cell(H.x.to_numpy(float), H.y.to_numpy(float), (lines or {}).get("HO")) if len(H) >= 10 else {"n": len(H), "b": None}
    for k, c in out.items():
        if c.get("b") is not None:
            sub = I if k == "pooled" else (H if k == "HO" else (I[keep] if k == "steps_out" else I[I.seg == k]))
            c["spearman"] = float(pd.Series(sub.x.to_numpy(float)).corr(pd.Series(sub.y.to_numpy(float)), method="spearman"))
    return out


def verdicts(cl: dict) -> dict:
    v_is = S.is_verdict(cl)
    return {"llm_in_sample": v_is, "clean_holdout": S.ho_verdict(v_is, cl["HO"])}


def quarterly_phases(p: pd.DataFrame) -> dict:
    I = D.segments(p)["IS"]
    bs, ts = [], []
    for ph in range(13):
        s = I.iloc[ph::13]
        c = S.hac_cell(s.x.to_numpy(float), s.y.to_numpy(float), lag=1)
        if c.get("b") is not None:
            bs.append(c["b"])
            ts.append(c["t"])
    return {"phases": len(bs), "n_each": int(len(I) // 13), "b_mean": float(np.mean(bs)), "t_mean": float(np.mean(ts)),
            "t_min": float(np.min(ts)), "t_max": float(np.max(ts)), "note": "lag-1 HAC on every 13th observation (non-overlapping changes)"}


def levels_arm(p: pd.DataFrame) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss

    I = D.segments(p)["IS"]
    out = {}
    for k in ("lvl", "beta"):
        a = I[k].to_numpy(float)
        out[k] = {"adf_p": float(adfuller(a, autolag="AIC")[1]), "kpss_p": float(kpss(a, regression="c", nlags="auto")[1])}
    c = S.hac_cell(I.lvl.to_numpy(float), I.beta.to_numpy(float), lag=13)
    out["levels_slope_beta_on_A"] = {k: c.get(k) for k in ("n", "b", "t", "corr")}
    out["note"] = "levels are reported only (the trend-on-trend trap; the registered test is in 13-week changes)"
    return out


def main_run() -> dict:
    pr = C.gate()
    L = pr["lines"]
    Dn = D.daily(C.NQF)
    t = D.tff_weekly()
    p = D.panel(D=Dn, t=t)
    steps = D.step_reports(t)
    cl = cells(p, L, steps)
    V = verdicts(cl)
    arms = {
        "x_asset_mgr_net_long_W": cells(D.panel(xcol="W", D=Dn, t=t), L),
        "x_lev_money_short_LS": cells(D.panel(xcol="LS", D=Dn, t=t), L),
        "x_nq_asset_mgr_long_placebo": cells(D.panel(xcol="A", code=C.CODE_NQ, D=Dn), L),
        "y_es_beta": cells(D.panel(fut=C.ESF, t=t), L),
        "y_correlation": cells(D.panel(kind="corr", D=Dn, t=t), L),
        "y_raw_return_beta": cells(D.panel(raw=True, D=Dn, t=t), L),
        "known_report_plus3_shutdown_in": cells(D.panel(anchor="report_plus3", include_shutdown=True, D=Dn), L),
    }
    arms["steps_out"] = cells(p[~D.spans_step(p, D.step_reports(t))].reset_index(drop=True), L)
    I = D.segments(p)["IS"]
    etf =I[I.known.astype(str) >= C.ETF_FROM]
    arms["etf_era_2024_01_11_2026_06"] = S.hac_cell(etf.x.to_numpy(float), etf.y.to_numpy(float), L["pooled"])
    arms["quarterly_phases"] = quarterly_phases(p)
    arms["levels"] = levels_arm(p)
    po = cl["pooled"]
    res = {"cells": cl, "verdict": V, "lines": L, "arms": arms, "p_decisive_IS": S.p_cal(po.get("t"), L["pooled"]["pass"]),
           "p_decisive_HO": S.p_cal(cl["HO"].get("t"), L["HO"]["pass"]) if cl["HO"].get("b") is not None else None,
           "n": {k: c.get("n") for k, c in cl.items()}, "premise_all_pass": pr["all_pass"],
           "ho_window": [str(D.segments(p)["HO"].known.min()), str(D.segments(p)["HO"].known.max())]}
    C.save("res.json", res)
    return res


def multiplicity() -> dict:
    from ai_trader.research import ledger as LG

    r = C.load("res.json")
    p = {"MEC-TFF-AMTIE": r["p_decisive_IS"]}
    root = C.ledger_root()
    nt = {"FORECAST": LG.n_trials("FORECAST", root=root), "PROGRAM": LG.n_trials("PROGRAM", root=root)}
    res = {"p_decisive_IS": p, "holm_programme": C.holm({k: v for k, v in p.items() if v is not None}), "n_trials": nt,
           "sidak_family": {k: C.sidak(v, nt["FORECAST"]) for k, v in p.items()}, "sidak_program": {k: C.sidak(v, nt["PROGRAM"]) for k, v in p.items()}}
    C.save("res_multiplicity.json", res)
    return res


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["run", "mult"]
    for k in parts:
        C.log("run", k)
        if k == "run":
            r = main_run()
            C.log(r["verdict"], {s: (c.get("n"), c.get("b"), c.get("t")) for s, c in r["cells"].items()})
        elif k == "mult":
            C.log(multiplicity())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
