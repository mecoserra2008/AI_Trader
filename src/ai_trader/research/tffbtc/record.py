"""TFFBTC result rows (block rules as registered, f80f225) and labelled post hoc diagnostics (no verdict weight).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tffbtc.record posthoc
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tffbtc.record rows <registration commit> <premise commit>

D-TFF-BTC: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-TFFBTC-BASIS and
OSA-COTR-BTC: llm_in_sample and clean_holdout with Holm within TFFBTC and Sidak at ledger n_trials(FORECAST) and PROGRAM as
harsh readings. The later reads write nothing today (tffbtc.later after 2028-01-10).
Post hoc (added after the registration; labelled, no verdict weight): OSA-COTR-BTC by crowd side; the leveraged-money arm's HO
design (why its HAC t is degenerate); MEC-TFFBTC-BASIS's HO leave-one-out range.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import data as D
from . import stats as S

KEEP = ("n", "b", "lb90", "ub90", "se", "t", "nw_t", "spearman", "corr", "pass", "contra", "pass_bare", "contra_bare")


def _slim(c: dict) -> dict:
    return {k: c[k] for k in KEEP if k in c}


def posthoc() -> dict:
    C.gate()
    t = D.tff_weekly()
    daily = D.btc_daily()
    out = {}
    P = D.cotr_panel(t, daily, crowd="W")
    I = P[P.seg == "IS"].reset_index(drop=True)
    for name, m in (("asset_mgr_long_crowd", I.s > 0), ("asset_mgr_short_crowd", I.s < 0)):
        sub = I[m].reset_index(drop=True)
        v = S.cotr_vars(sub)
        v["X"] = v["X"][:, [0, 2, 3, 4, 5]]          # one side: the side dummy is constant
        out[name] = S.cotr_fit(v)
    PS_ = D.cotr_panel(t, daily, crowd="S")
    H = PS_[PS_.seg == "HO"].reset_index(drop=True)
    vi, vh = S.cotr_vars(PS_[PS_.seg == "IS"].reset_index(drop=True)), S.cotr_vars(H)
    bb = np.linalg.lstsq(vi["X"], vi["y"], rcond=None)[0]
    e = vh["y"] - vh["X"] @ bb
    out["lev_arm_HO_design"] = {"n": len(H), "c_min": float(H.c.min()), "c_max": float(H.c.max()), "c_sd": float(H.c.std()),
                                "corr_c_time": float(np.corrcoef(H.c, np.arange(len(H)))[0, 1]),
                                "corr_resid_c": float(np.corrcoef(e, H.c)[0, 1]), "side_long_share": float((H.s > 0).mean())}
    bd = D.basis_daily()
    p = D.weekly_pairs(t, bd)
    h = p[p.seg == "HO"].reset_index(drop=True)
    loo = [S.slope(np.delete(h.zB.to_numpy(float), i), np.delete(h.zL.to_numpy(float), i)) for i in range(len(h))]
    out["basis_HO_leave_one_out"] = {"n": len(h), "min": float(min(loo)), "max": float(max(loo)),
                                     "pairs": [str(r) for r in h.report], "largest_abs_zB": float(np.max(np.abs(h.zB)))}
    C.save("post_hoc.json", out)
    return out


def rows(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    B, R, M, PH = C.load("res_basis.json"), C.load("res_cotr.json"), C.load("res_multiplicity.json"), C.load("post_hoc.json")
    a, b, c, d = P["a"], P["b"], P["c"], P["d"]
    C.record("D-TFF-BTC", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "DESKAUD",
              "all_pass": pr["all_pass"], "checks": pr["checks"],
              "tff": {k: a[k] for k in ("raw_rows", "raw_first", "raw_last", "rows_per_year", "duplicate_report_dates", "micro_code_133742_present",
                                        "release_minus_report_days", "holiday_shifted", "shutdown_reports", "used_weekly_by_period")},
              "pairs_by_period": a["pairs_by_period"], "pairs_roll": a["pairs_roll"], "leg_noise": a["leg_noise"],
              "rb1_futcarry": {s: v["got"] for s, v in b["futcarry"]["cells"].items()} | {"exact": b["futcarry"]["exact"]},
              "rb1_c15": b["c15"], "ps1d_basis": {k: c["primary"][k] for k in ("size_bare", "lines", "size_registered", "power")},
              "ps1d_basis_later": c["later"], "ps1d_cotr": {k: d["asset_mgr"][k] for k in ("size_bare", "lines", "size_registered", "power")},
              "ps1d_cotr_later": d["later"], "pins": pr["pins"], "inputs": pr["inputs"]},
             note=("TFFBTC premise outputs: TFF CME Bitcoin 455 rows 2018-04-10 .. 2026-12-16, one market, 0 duplicates, Micro absent, FEEDQA release "
                   "rule (26 shutdown reports out); RB-1 FUTCARRY carry table (E1 -16.44 / E2 +1.15 / GAP +3.41 / HO +0.38 %/yr) and C15's 71 "
                   "LM-high flags exact; yfinance basis leg ~91 % timing noise; pairs IS 300 / HO 19; the bare CBB rule falsely passed 8-16 % -> "
                   "studentized lines; COTR HAC 12-27 % -> lines; power basis IS 0.86 / HO 0.14 at rho 0.2 (later read), COTR IS 0.59 / HO 0.09 "
                   "(later read) (descriptive placeholder verdict)"),
             data="data/research/tffbtc/premise.json", registry=registry)
    nt = M["n_trials"]
    hid = "MEC-TFFBTC-BASIS"
    V, cl = B["verdict"], B["cells"]
    arms = {k: ({s: _slim(x) for s, x in v.items()} if isinstance(v, dict) and "pooled" in v else (v if k == "levels" else _slim(v)))
            for k, v in B["arms"].items()}
    common = {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY,
              "prior": C.PRIOR[hid], "lines": B["lines"]}
    po, ho = cl["pooled"], cl["HO"]
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common | {"cells": {k: _slim(cl[k]) for k in ("pooled", *C.PERIODS)}, "decisive_p": M["p_decisive_IS"][hid],
                       "holm_programme": M["holm_programme"].get(hid), "sidak": {"family": M["sidak_family"][hid], "program": M["sidak_program"][hid]},
                       "arms": arms, "power_premise": c["primary"]["power"]},
             note=(f"TFFBTC {hid} llm_in_sample: {V['llm_in_sample']}; slope of zL (weekly change of CME Bitcoin leveraged money's net short / OI) on "
                   f"zB (weekly change of the CME annualised basis), {po['n']} pairs 2018-04 .. 2026-06: b {po['b']:+.3f} [{po['lb90']:+.3f}, {po['ub90']:+.3f}], "
                   f"t {po['t']:.2f} < 2.123; periods P1 {cl['P1']['b']:+.3f} / P2 {cl['P2']['b']:+.3f} (t {cl['P2']['t']:.2f}) / P3 {cl['P3']['b']:+.3f} / "
                   f"P4 {cl['P4']['b']:+.3f}, none contradicts; Bybit leg only {B['arms']['bybit_leg_only']['pooled']['b']:+.3f} (t "
                   f"{B['arms']['bybit_leg_only']['pooled']['t']:.2f}), asset managers {B['arms']['asset_mgr_zW']['pooled']['b']:+.3f}; calibrated p "
                   f"{M['p_decisive_IS'][hid]:.3f}; Sidak FORECAST / PROGRAM 1.0."),
             data="data/research/tffbtc/res_basis.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common | {"cell": _slim(ho), "power_premise": c["primary"]["power"], "later_read": f"{hid}-L",
                       "post_hoc_leave_one_out": PH["basis_HO_leave_one_out"]},
             note=(f"TFFBTC {hid} clean_holdout: {V['clean_holdout']} (the rule needs IS supports); {ho['n']} pairs 2026-07 .. 12-16: b {ho['b']:+.3f} "
                   f"[{ho['lb90']:+.3f}, {ho['ub90']:+.3f}], t {ho['t']:.2f} > the HO line 2.722 (Spearman {ho['spearman']:.2f}; leave-one-out "
                   f"{PH['basis_HO_leave_one_out']['min']:+.2f} .. {PH['basis_HO_leave_one_out']['max']:+.2f}): the footprint shows in 2026H2 only; "
                   f"premise HO power 0.14 at rho 0.2; IP-1 {hid}-L reads calendar 2027."),
             data="data/research/tffbtc/res_basis.json", registry=registry)
    hid = "OSA-COTR-BTC"
    A, LV = R["asset_mgr"], R["lev_money_arm"]
    common = {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY,
              "prior": C.PRIOR[hid], "lines": A["lines"]}
    fi, h = A["IS"], A["HO"]
    C.record(hid, "llm_in_sample", A["verdict"]["llm_in_sample"],
             common | {"IS": fi, "with_crowd_target_IS": A["with_crowd_target_IS"], "periods": A["periods"], "decisive_p": M["p_decisive_IS"][hid],
                       "holm_programme": M["holm_programme"].get(hid), "sidak": {"family": M["sidak_family"][hid], "program": M["sidak_program"][hid]},
                       "arms": {"lev_money": {"IS": LV["IS"], "with_crowd_target_IS": LV["with_crowd_target_IS"], "periods": LV["periods"], "verdict": LV["verdict"]}},
                       "post_hoc_by_side": {k: PH[k] for k in ("asset_mgr_long_crowd", "asset_mgr_short_crowd")},
                       "power_premise": d["asset_mgr"]["power"]},
             note=(f"TFFBTC {hid} llm_in_sample: {A['verdict']['llm_in_sample']}; {fi['n']} weekly origins: beta_c {fi['beta_c']:+.3f} on |z156| of asset "
                   f"managers' net long share, HAC t {fi['t']:.2f} > 1.783, partial r {fi['partial_r']:.3f}; periods P1 {A['periods']['P1']['t']:+.2f} / "
                   f"P2 {A['periods']['P2']['t']:+.2f} / P3 {A['periods']['P3']['t']:+.2f} / P4 {A['periods']['P4']['t']:+.2f} (t); with-crowd target "
                   f"t {A['with_crowd_target_IS']['t']:+.2f}; Holm {M['holm_programme'][hid]:.4f}; Sidak FORECAST {M['sidak_family'][hid]:.2f} / PROGRAM "
                   f"{M['sidak_program'][hid]:.2f} (does not survive the harsh readings); X-beyond-Y prior 0.02."),
             data="data/research/tffbtc/res_cotr.json", registry=registry)
    C.record(hid, "clean_holdout", A["verdict"]["clean_holdout"],
             common | {"HO": {k: h[k] for k in ("n", "slope", "se", "t", "df", "p_one_sided")}, "ho_window": A["ho_window"],
                       "arms": {"lev_money_HO": {k: LV["HO"][k] for k in ("n", "slope", "t")}, "lev_money_HO_design_post_hoc": PH["lev_arm_HO_design"]},
                       "later_read": f"{hid}-L", "power_premise": d["asset_mgr"]["power"]},
             note=(f"TFFBTC {hid} clean_holdout: {A['verdict']['clean_holdout']}; {h['n']} origins 2026-07-07 .. 11-21: residual slope {h['slope']:+.2f}, "
                   f"t {h['t']:.2f} < the HO line 3.779 (the bare t(20) rule falsely passes 27 %); premise HO power 0.09; IP-1 {hid}-L reads 2027."),
             data="data/research/tffbtc/res_cotr.json", registry=registry)


if __name__ == "__main__":
    if sys.argv[1] == "posthoc":
        C.log(posthoc())
    else:
        rows(sys.argv[2], sys.argv[3])
