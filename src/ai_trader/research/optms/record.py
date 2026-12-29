"""Record OPTMS result rows (research/hypotheses_results.jsonl) from data/research/optms/{results,repro}.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optms.record
H-OPTMS-6 is a forward read: no row until optms.f6.read (on or after 45 valid recorder days from 2026-12-30).
"""

from __future__ import annotations

import json

from ai_trader.research.hypotheses import record
from ai_trader.research.optms import common as C

REG = "a83abe9"
DATA = "data/research/deribit_ticks (read-only) -> data/research/optms; PAYSCAN/TCAL outputs; Tardis first-of-month quotes; deribit_rec"


def _seg(x: dict) -> dict:
    return {k: x.get(k) for k in ("n", "mean", "se", "t", "p_lt", "p_gt", "lag", "n_prints", "first", "last", "bar")}


def run() -> list[dict]:
    R = json.loads((C.OUT / "results.json").read_text())
    P = json.loads((C.OUT / "repro.json").read_text())
    V, H, Hh, raw, rawh, hs = R["verdicts"], R["holm_is"], R["holm_ho"], R["p_is_raw"], R["p_ho_raw"], R["harsh"]
    common = {"registered": REG, "family_label": "OPTMS (ledger OPTIONS)", "n_trials_OPTIONS": R["n_trials_OPTIONS"],
              "n_trials_PROGRAM": R["n_trials_PROGRAM"], "holm_is": H, "holm_ho": Hh, "tier3a": False}
    rows = []
    flag = R["flag_mark_vs_mid"]
    td = P["d_tardis"]
    # D-OPTMS-0
    rows.append(record("D-OPTMS-0", "pooled", "inconclusive", {
        "descriptive": True, **common,
        "a_payscan": {"reproduced": P["a_payscan"]["reproduced"], "diff_pp": P["a_payscan"]["diff_pp"], "ok": P["a_payscan"]["ok"],
                      "decomp_is_pct": P["a_payscan"]["decomp_is_pct"], "r_star": P["a_payscan"]["r_star"]},
        "b_tcal": {c: P["b_tcal"][c]["max_abs_diff"] for c in C.COINS} | {"ok": P["b_tcal"]["ok"]},
        "c_pit": {"n": P["c_pit"]["n"], "ok_registered_threshold": P["c_pit"]["ok"], "max_b76_rel_err": P["c_pit"]["max_b76_rel_err"],
                  "all_ts_expiry_qhat_checks_pass": all(r["ts_in_day"] and r["expiry_after_ts"] and r["q_match"] for r in P["c_pit"]["rows"]),
                  "n_b76_within_3pct": sum(r["b76_rel_err"] < 0.03 for r in P["c_pit"]["rows"])},
        "d_tardis": {c: td[c] for c in C.COINS} | {"flag_mark_vs_mid_gt_0p3": flag},
        "e_recorder": [{k: r.get(k) for k in ("coin", "day", "n", "med_rq", "med_r_mark", "med_mark_dev", "med_half_over_qhat", "med_half_pct")}
                       for r in P["e_recorder"]["rows"]]},
        note="Reproductions exact: PAYSCAN VRP-7D-ATM-BTC (0.397 / 0.464 / 0.372 / 0.556 %) and TCAL betas (diff 0). PIT: timestamps, expiry and q_hat pass on 12 rows; "
             "the Black-76-at-trade-IV price check fails the registered 3 % on 6 long-dated rows because F = index ignores the forward basis (deviation, diary). "
             "Tardis FLAG: median |mark - book mid| / half 0.49 BTC, 0.42 ETH (> 0.3); prints at hour starts pay ~1.0x the real half-spread vs the real mid.", data=DATA))
    # H-OPTMS-1
    o1 = R["OPTMS-1"]
    m1 = {**common, "is": _seg(o1["primary"]["IS"]), "ho": _seg(o1["primary"]["HO"]), "p_is_raw": raw["H-OPTMS-1"], "p_ho_raw": rawh["H-OPTMS-1"],
          "harsh": hs["H-OPTMS-1"], "flag_mark_vs_mid": flag,
          "per_coin": {c: {sg: _seg(o1[f"coin_{c}"][sg]) for sg in ("IS", "HO")} for c in C.COINS},
          "arms": {k: {sg: {"n": v[sg]["n"], "mean": v[sg]["mean"], "t": v[sg]["t"]} for sg in ("IS", "HO")} for k, v in o1["arms"].items()},
          "log_version": {sg: _seg(o1["log_version"][sg]) for sg in ("IS", "HO")} | {"n_days_m_le_0": o1["log_version"]["n_days_m_le_0"]},
          "ar1_daily": o1["ar1_daily"], "levels_pct_of_premium": o1["levels"],
          "tardis_real_quote": {c: {k: td[c][k] for k in ("cell_med_r_real", "cell_med_half_over_qhat", "med_r_vs_mid0", "med_abs_dev")} for c in C.COINS},
          "verdict_is_segment": V["H-OPTMS-1"]["IS"], "verdict_ho_segment": V["H-OPTMS-1"]["HO"], "block_verdict": V["H-OPTMS-1"]["overall"]}
    note1 = ("Mark-based effective / TCAL-model half-spread, 7d ATM screen prints: IS {:.3f} ({} days), HO {:.3f} ({} days), bar 0.75. FLAGGED (registered rule): "
             "Deribit's mark is not the mid (Tardis median |mark - mid| / half 0.49 / 0.42); against real quotes takers pay ~the full half-spread, and the real "
             "half-spread is 0.62x (BTC) / 0.45x (ETH) the TCAL model on the 13 Tardis days. The low ratio mostly measures where takers trade relative to the mark "
             "(a selected sample), not the cost of a scheduled trade.").format(o1["primary"]["IS"]["mean"], o1["primary"]["IS"]["n"], o1["primary"]["HO"]["mean"],
                                                                             o1["primary"]["HO"]["n"])
    for sg, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(record("H-OPTMS-1", seg, V["H-OPTMS-1"][sg], m1, note=note1, data=DATA))
    # H-OPTMS-7
    o7 = R["OPTMS-7"]
    m7 = {**common, "is": _seg(o7["primary"]["IS"]), "ho": _seg(o7["primary"]["HO"]), "p_is_raw": raw["H-OPTMS-7"], "harsh": hs["H-OPTMS-7"],
          "per_coin": {c: {sg: _seg(o7[f"coin_{c}"][sg]) for sg in ("IS", "HO")} for c in C.COINS},
          "info": {k: {sg: {"n": v[sg]["n"], "mean": v[sg]["mean"]} for sg in ("IS", "HO")} for k, v in o7.items() if k.startswith("o7|")},
          "verdict_is_segment": V["H-OPTMS-7"]["IS"], "block_verdict": V["H-OPTMS-7"]["overall"]}
    for sg, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(record("H-OPTMS-7", seg, V["H-OPTMS-7"][sg], m7, data=DATA,
                           note="OTM put wings: two-sided traded mid minus mark {:+.3f} vol pt IS, {:+.3f} HO (bar +0.5): the mark is unbiased for the traded mid "
                                "to within ~0.05 vol pt.".format(o7["primary"]["IS"]["mean"], o7["primary"]["HO"]["mean"])))
    # H-OPTMS-5
    o5 = R["OPTMS-5"]
    m5 = {**common, "n_liq": o5["n_liq"], "p_is_raw": raw["H-OPTMS-5"], "harsh": hs["H-OPTMS-5"],
          **{sg.lower(): {k: v for k, v in o5[sg].items() if k != "ratio_part"} | {"ratio_part": _seg(o5[sg]["ratio_part"])} for sg in ("IS", "HO")},
          "verdict_is_segment": V["H-OPTMS-5"]["IS"], "block_verdict": V["H-OPTMS-5"]["overall"]}
    for sg, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(record("H-OPTMS-5", seg, V["H-OPTMS-5"][sg], m5, data=DATA,
                           note="Registered mean of D = e_liq - 2 e_match (vol pts) is dominated by near-zero-vega prints (IS mean ~ -3e14; registration oversight, diary); "
                                "medians: e_liq {:.2f} vs e_match {:.2f} IS, {:.2f} vs {:.2f} HO, median D < 0 in both; reversion {:.2f} IS / {:.2f} HO "
                                "(bootstrap p {:.3f} / {:.3f}). No 2x concession.".format(o5["IS"]["median_e_liq"], o5["IS"]["median_e_match"], o5["HO"]["median_e_liq"],
                                                                                          o5["HO"]["median_e_match"], o5["IS"]["rev"], o5["HO"]["rev"],
                                                                                          o5["IS"]["p_rev"], o5["HO"]["p_rev"])))
    # H-OPTMS-2 (gate opened by the registered rule)
    o2 = R["OPTMS-2"]["sell"]
    m2 = {**common, "tier3a": True, "tier3a_pass": R["OPTMS-2"]["sell"]["tier3a"], "gate_open": R["gate_OPTMS-2_open"], "flag_mark_vs_mid": flag,
          "is": {k: o2["IS"].get(k) for k in ("n", "mean", "t", "p_gt", "p_lt", "mean_cash_pct", "mean_r_wf", "share_extrapolated", "dsr")},
          "ho": {k: o2["HO"].get(k) for k in ("n", "mean", "t", "p_gt", "p_lt", "mean_cash_pct", "mean_r_wf")},
          "is_measured_only": {k: o2["IS_measured_only"].get(k) for k in ("n", "mean", "t", "p_gt")},
          "pooled_side_ratio": {sg: {k: R["OPTMS-2"]["both"][sg].get(k) for k in ("n", "mean", "t", "p_gt")} for sg in ("IS", "HO")},
          "p_is_raw": raw["H-OPTMS-2"], "harsh": hs["H-OPTMS-2"], "verdict_is_segment": V["H-OPTMS-2"]["IS"], "block_verdict": V["H-OPTMS-2"]["overall"]}
    for sg, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(record("H-OPTMS-2", seg, V["H-OPTMS-2"][sg], m2, data=DATA,
                           note="Descriptive re-costing of PAYSCAN's B7 weekly short straddle at the (flagged, optimistic) mark-based sell-side ratio ~0.12: net of T-bill "
                                "{:+.3f} %/wk IS (t {:.2f}, 286 trades, 72 % at the extrapolated IS ratio), {:+.3f} %/wk HO (t {:.2f}, 24). Non-spread costs "
                                "(hedge, fees, funding, delivery: 0.29 % IS) leave too little of the 0.40 % gross.".format(o2["IS"]["mean"] * 100, o2["IS"]["t"],
                                                                                                                         o2["HO"]["mean"] * 100, o2["HO"]["t"])))
    # D-OPTMS-1
    d1 = R["D-OPTMS-1"]
    rows.append(record("D-OPTMS-1", "pooled", "inconclusive", {
        "descriptive": True, **common, "break_even_r_star": d1["break_even_r_star"], "rates": d1["rates"],
        "cost_tables": {k: v for k, v in d1.items() if k not in ("rates", "break_even_r_star")}, "reopen_condition_met_as_registered": R["reopen_condition_met"],
        "flag_mark_vs_mid": flag},
        note="Straddle round trip at the registered sell-side ratio: {:.3f} % IS vs gross 0.397 % (break-even r* {:.2f}); META2 reopen condition met AS REGISTERED "
             "but flagged. Post hoc real-quote sensitivity (Tardis BTC, scheduled seller at the real half-spread, 0.62x the model): {:.3f} % IS > 0.397 %.".format(
                 d1["registered_sell"]["IS|all"]["cost_eff_pct"], d1["break_even_r_star"], d1["post_hoc_tardis_scheduled_seller"]["IS|all"]["cost_eff_pct"]),
        data=DATA))
    return rows


if __name__ == "__main__":
    out = run()
    print(len(out), "rows:", [(r["id"], r["segment"], r["verdict"]) for r in out])
