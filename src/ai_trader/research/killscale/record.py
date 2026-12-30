"""Record KILLSCALE / RISKDEC results (ai_trader.research.hypotheses.record on origin's registry; appends captured for AC-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.killscale.record killscale|riskdec

D-ids: one `pooled` row, verdict `inconclusive` as a placeholder, metrics.result 'descriptive' (as KILLMON / KILLFUT). Measured
claims: one row per segment with the registered verdicts. No balance / equity / margin amount is in any row.
"""

from __future__ import annotations

import sys

from . import common as C

REG = "6fccf8b"
PREMISE = "22108db"


def _base(family_kind: str | None = None) -> dict:
    m = {"registered": REG, "premise_commit": PREMISE, "family": "DESKAUD", "ledger_family": "FORECAST"}
    if family_kind:
        m["kind"] = family_kind
    return m


def _d(hid: str, metrics: dict, note: str, programme: str) -> dict:
    m = {**_base(), "result": "descriptive", "bug": False, "n_trials_counted": False, **metrics}
    return C.record(hid, "pooled", "inconclusive", m, note, programme)


def killscale() -> list[dict]:
    C.registry_patch()
    n = {"FORECAST": C.n_trials("FORECAST"), "PROGRAM": C.n_trials("PROGRAM")}
    rows = []
    P = C.load("D-KILLSCALE-P.json")
    rows.append(_d("D-KILLSCALE-P", {"checks": P["checks"], "n_pass": P["n_pass"], "n_checks": P["n_checks"], "all_pass": P["all_pass"],
                                     "power": P["parts"]["d"]["stated"], "later_read_needed": P["parts"]["d"]["later_read_needed"]},
                   f"Premise {P['n_pass']} / {P['n_checks']} checks pass (RB-1 exact: KILLMON / KILLFUT SPRT c, D-KILL-FUT calibration, D-ER-GATE-NET, D-MM-LIQ); "
                   "OSA-RSD-ROLL's holdout rule amended by PS-1(d) before registration.", "KILLSCALE"))
    M = C.load("MEC-HOLDR-XR.json")
    cells = {k: {kk: v[kk] for kk in ("n", "weeks", "rho", "lb90", "ci90", "passes", "below")} for k, v in M["cells"].items()}
    for seg in ("llm_in_sample", "clean_holdout"):
        rows.append(C.record("MEC-HOLDR-XR", seg, M["verdict"][seg], {**_base("mechanical"), "n_trials": n, "segment_verdicts": M["verdict"], "cells": cells,
                                                                        "arm_R_fund_rho": {k: v["rho"] for k, v in M["arms"]["R_fund"].items()},
                                                                        "arm_other": M["arms"]["other"]},
                             "Spearman(hold_h, R) by era: spec A 0.79-0.84 in every era (passes); spec B 0.32-0.46 (2021-22 lb90 0.27 and HO 0.20 fail, "
                             "2023-24 and 2025-26H1 pass); no cell's ci90 lies below 0.40.", "KILLSCALE"))
    O = C.load("OSA-RSD-ROLL.json")
    oc = {k: {kk: v.get(kk) for kk in ("quarters", "trades", "L", "ratio", "ci90", "inside", "outside")} for k, v in O["cells"].items()}
    for seg in ("llm_in_sample", "clean_holdout"):
        rows.append(C.record("OSA-RSD-ROLL", seg, O["verdict"][seg], {**_base("own structural vs alternative"), "n_trials": n, "segment_verdicts": O["verdict"],
                                                                        "cells": oc, "ho_sim": O["ho_sim"], "msle": O["msle"], "beats": O["beats"],
                                                                        "arms": {a: {"cells": {k: {"L": v.get("L"), "ci90": v.get("ci90")} for k, v in O["arms"][a]["cells"].items()},
                                                                                     "verdict": O["arms"][a]["verdict"]} for a in ("window_180d", "winsor_1_99_full_sample", "R_fund")},
                                                                        "arm_rate_and_deff": O["arms"]["rate_and_deff"]},
                             "Trailing-year variance of net R vs the next quarter: L +1.40 / +1.43 (2022-23), -0.55 / -0.42 (2024-26H1), +0.95 / +0.94 (HO) for A / B; "
                             "intervals far wider than the band (IS inconclusive); HO spec A outside the band and the simulated range (contradicts). "
                             "Quarterly per-trade sd ranges 0.9-11.1 R: one long winner sets a quarter's variance.", "KILLSCALE"))
    S = C.load("D-SPRT-STUD.json")
    slim = {}
    for sl, v in S["sleeves"].items():
        slim[sl] = {"context": v["context"], "fixed_c": {"c": v["fixed_c"]["c"], "cells": v["fixed_c"]["cells"]},
                    "stats": {st: {"b": x["b"], "cells": {k: {kk: y[kk] for kk in ("b", "P_kill_m_+0.10", "P_kill_m_+0.00", "P_kill_m_-0.30", "P_kill_365d_m_-0.30")}
                                                          for k, y in x["cells"].items()}, "scale_error_map": x["scale_error_map"]} for st, x in v["stats"].items()}}
    rows.append(_d("D-SPRT-STUD", {"sleeves": slim}, "Studentized SPRT across eras (see research/reports/killscale_2026-12-30.md section 3).", "KILLSCALE"))
    RC = C.load("D-SPRT-ROLLC.json")
    rows.append(_d("D-SPRT-ROLLC", {"sleeves": {sl: {"fixed_c": v["fixed_c"], "by_era": v["by_era"], "c_trail_path": v["c_trail_path"]} for sl, v in RC["sleeves"].items()}},
                   "Quarterly re-set c from the trailing year (report section 4).", "KILLSCALE"))
    CD = C.load("D-KILL-CRYDAY.json")
    slim = {}
    for sl, v in CD["sleeves"].items():
        slim[sl] = {"unit": v["unit"], "S_grid_full": v["S_grid_full"], "S_grid_by_era": v["S_grid_by_era"], "calibration": v["calibration"],
                    "cells": {k: {lab: {r: {kk: o[kk] for kk in ("P_kill_within_1y", "P_kill_within_3y", "P_kill_within_5y")} for r, o in x["rules"].items()
                                        if r in ("CUSUM", "SPRT", "GS", "ROLL_daily")} for lab, x in cell.items()} for k, cell in v["cells"].items()},
                    "arm_edge_mapping": {k: {lab: {r: o["P_kill_within_3y"] for r, o in x["rules"].items() if r in ("CUSUM", "SPRT", "GS")} for lab, x in a["oc"].items()}
                                         for k, a in v["arm_edge_mapping"].items()}}
    rows.append(_d("D-KILL-CRYDAY", {"sleeves": slim}, "Calendar-time vol-scaled crypto kill unit (report section 5).", "KILLSCALE"))
    return rows


def riskdec() -> list[dict]:
    C.registry_patch()
    rows = []
    M = C.load("D-PRIORNET-MARGIN.json", C.OUT_RD)
    rules = {k: {kk: v[kk] for kk in ("blocked", "share", "mean_R_blocked", "mean_R_passed", "mean_R_fund_blocked", "mean_R_fund_passed", "by_era", "by_side", "by_tier",
                                      "sleeve_sharpe")} for k, v in M["rules"].items()}
    rows.append(_d("D-PRIORNET-MARGIN", {"rb1_ok": M["rb1"]["ok"], "rules": rules}, "E[R] gate margin rules replayed on 4,941 WS16 entries (riskdec report section 1).", "RISKDEC"))
    X = C.load("D-XMARGIN-STRESS.json", C.OUT_RD)
    PH = C.load("D-XMARGIN-STRESS_posthoc_entry_loss.json", C.OUT_RD)
    slim = {sp: {b: {w: {kk: v[kk] for kk in ("days", "share_raw_gt_thr", "share_stopaware_gt_thr", "share_single_gt_thr", "share_raw_gt_half_thr", "raw_q", "stopaware_q",
                                               "raw_max", "stopaware_max", "by_era")} for w, v in x["windows"].items()} for b, x in X["specs"][sp].items()} for sp in X["specs"]}
    rows.append(_d("D-XMARGIN-STRESS", {"config": X["config"], "threshold": X["threshold"], "specs": slim, "flags": X["flags"],
                                        "posthoc_entry_loss_not_registered": PH["specs"]},
                   "Basket adverse moves vs the 10 % config worst case; flags only, no balance or equity read (riskdec report section 2).", "RISKDEC"))
    L = C.load("D-MMLEV-SET.json", C.OUT_RD)
    cfg = {k: {kk: v[kk] for kk in ("leverage", "n_symbols", "n_liq_first_now", "single_leverage_clearing_all", "L_star_q", "n_no_leverage_clears",
                                    "margin_multiple_median", "margin_multiple_at_single_L")} for k, v in L["configs"].items()}
    rows.append(_d("D-MMLEV-SET", {"rb1": L["rb1"], "configs": cfg}, "MM leverage that clears the USD exit (ratios only; riskdec report section 3).", "RISKDEC"))
    return rows


if __name__ == "__main__":
    r = {"killscale": killscale, "riskdec": riskdec}[sys.argv[1]]()
    C.log(len(r), "rows recorded")
