"""TIERSHR bookkeeping: result rows via hypotheses.record (captured appends) and diary entries. Not frozen (added after the
run). Rows are captured LF under data/research/tiershr/append/ for the commit on origin's blobs.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tiershr.record
"""

from __future__ import annotations

import json

from scipy import stats as sst

from ai_trader.research import ledger as LG
from ai_trader.research.bystream import common as BS

from . import common as C

CAP = C.OUT / "append"
DATA = "data/research/tiershr/res_mec.json, res_rep.json, premise*.json (bookx/streams.parquet sha 54d7badbf0b34857)"
V = "tiershr.v1"
COMMON = {"premise_commit": "e503bb8", "registered_commit": "5f49ed8", "ledger_commit": "b1843a8", "run_code": "tiershr.run frozen at e503bb8"}


def sidak(p: float, n: int) -> float:
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** n)


def main() -> None:
    m, r = C.load("res_mec.json"), C.load("res_rep.json")
    pc, ps, pr, pt = (C.load(f"premise_{k}.json") for k in ("counts", "slope", "rep", "strict"))
    nF, nT, nP = LG.n_trials("FORECAST"), LG.n_trials("TREND"), LG.n_trials("PROGRAM")
    # ---------------------------------------------------------------- MEC-TIER-SHRINK-1218
    p = m["primary"]
    L = p["lines"]
    # a p-like reading for the harsh corrections: per family, normal tail of (0.50 - b) / sd(dev); the max is decisive
    pf = {k: float(1 - sst.norm.cdf((C.BOUND - p["b"]) / v["sd"])) for k, v in L["families"].items() if v["sd"] > 0}
    pmax = max(pf.values())
    met = {"b": p["b"], "a": p["a"], "b_T": p["b_T"], "a_T": p["a_T"], "n_T": p["n_T"], "upper": L["upper"], "lower": L["lower"],
           "widest_up": L["widest_up"], "families": L["families"], "haircut": p["haircut"], "haircut_band": p["haircut_band"],
           "margin_under_bound": C.BOUND - L["upper"], "p_like_by_family": pf, "p_decisive": pmax,
           "sidak_FORECAST": sidak(pmax, nF), "n_trials_FORECAST": nF, "sidak_PROGRAM": sidak(pmax, nP), "n_trials_PROGRAM": nP,
           "arms": {k: ({kk: vv for kk, vv in v.items() if kk not in ("families", "origins")} if isinstance(v, dict) else v) for k, v in m["arms"].items()},
           "power_x05_premise": ps["power_x05"], "size_premise": ps["size_raw"], "kind": "mechanical (measurement)", "tier3a": False} | COMMON
    note = (f"mechanical verdict per registration 5f49ed8: b {p['b']:.3f} (mean of nine per-origin slopes, range {min(p['b_T']):.2f} .. "
            f"{max(p['b_T']):.2f}); upper {L['upper']:.3f} (family-clustered bootstrap widest) < 0.50 by {C.BOUND - L['upper']:.3f}; "
            f"haircut 1 - b = {p['haircut']:.2f}, band {p['haircut_band'][0]:.2f} .. {p['haircut_band'][1]:.2f}. The tier-selected streams "
            f"(115) had mean IS Sharpe {m['arms']['tier_selected']['mean_is_sr']:.2f} and mean forward {m['arms']['tier_selected']['mean_fwd_sr']:.2f}. "
            "Hindsight (families designed 2026-11/12) biases b upward: the haircut is a lower bound. llm_in_sample only")
    BS.record("MEC-TIER-SHRINK-1218", "llm_in_sample", p["verdict"], met, note, data=DATA, programme="TIERSHR", version=V, cap_dir=CAP)
    # ---------------------------------------------------------------- REP-BOOKTIER-1218
    q = r["primary"]
    met = {"D_mean": q["D"], "sr_selected_pooled": q["sr_S_pooled"], "sr_eligible_pooled": q["sr_E_pooled"], "lines": q["lines"], "q": q["q"],
           "p": q["p"], "p_decisive": q["p"]["max"], "sidak_FORECAST": sidak(q["p"]["max"], nF), "n_trials_FORECAST": nF,
           "sidak_PROGRAM": sidak(q["p"]["max"], nP), "n_trials_PROGRAM": nP, "verdict_q95_arm": q["verdict_q95_arm"],
           "per_origin": [{k: v for k, v in x.items() if k != "selected"} for x in q["per_origin"]], "arms": r["arms"],
           "power_x05_premise": pr.get("power_k05_x05_q975"), "size_premise_q975": pr.get("size_max_q975"),
           "kind": "replication", "tier3a": False} | COMMON
    note = (f"mechanical verdict per registration 5f49ed8 (q975 lines, premise fix): D {q['D']:.3f} vs hi {q['lines']['hi']:.3f} / lo "
            f"{q['lines']['lo']:.3f}; decisive p {q['p']['max']:.2f}; the selected book's pooled forward Sharpe {q['sr_S_pooled']:.2f} "
            f"(eligible {q['sr_E_pooled']:.2f}) fails the clause as well. BKTIER's 2019-25 support does not replicate on 2010-18; "
            "the family-permutation centre (+0.28) alone exceeds D")
    BS.record("REP-BOOKTIER-1218", "llm_in_sample", q["verdict"], met, note, data=DATA, programme="TIERSHR", version=V, cap_dir=CAP)
    # ---------------------------------------------------------------- PH-TIERSTRICT-1218 (not run)
    BS.record("PH-TIERSTRICT-1218", "llm_in_sample", "inconclusive",
              {"not_run": True, "reason": "not_run_power_gate", "best_unseen_design": pt["best_unseen_design"], "best_power_raw": pt["best_power_raw"],
               "designs": pt["designs"], "n_trials_TREND": nT, "kind": "post hoc", "tier3a": False} | COMMON,
              "not run: D-TIERSTRICT-POWER's best unseen design reaches 0.20 < 0.25 (registered gate); no statistic computed",
              data="data/research/tiershr/premise_strict.json", programme="TIERSHR", version=V, cap_dir=CAP)
    # ---------------------------------------------------------------- descriptive ids
    BS.record("D-TIERSHR-P", "llm_in_sample", "inconclusive",
              {"checks": C.load("premise.json")["checks"], "rb1": C.load("premise_rb1.json")["pooled_D"],
               "eligible": [o["eligible"] for o in pc["origins"]], "spec_reconcile": pc["spec_reconcile"],
               "tier_selected": pc["tier_subset"], "units": {k: v for k, v in pc["units"].items() if k != "weekday_by_family"},
               "slope_calibration": {k: {kk: v[kk] for kk in ("supports_rate", "contradicts_rate", "b_q50", "upper_median")} for k, v in ps["calibration"].items()},
               "rep_rule": pr["rule"], "rep_size": [pr["size"], pr["size_common_drift"], pr.get("size_max_q975")], "descriptive": True, "tier3a": False} | COMMON,
              "TIERSHR premise: RB-1 exact; counts reconciled; slope rule calibrated at q95; REP fixed to q975", data=DATA,
              programme="TIERSHR", version=V, cap_dir=CAP)
    BS.record("D-TIERSTRICT-POWER", "llm_in_sample", "inconclusive",
              {"designs": pt["designs"], "best_unseen_design": pt["best_unseen_design"], "launch_PH_TIERSTRICT": pt["launch_PH_TIERSTRICT"],
               "descriptive": True, "tier3a": False} | COMMON,
              "best unseen design C (monthly stagger 2010-18) power 0.20 raw / 0.10 x 0.5 at 0.3 Sharpe; MDE 0.70", data="data/research/tiershr/premise_strict.json",
              programme="TIERSHR", version=V, cap_dir=CAP)
    sp = json.loads((C.OUT / "spotled" / "premise.json").read_text(encoding="utf-8"))
    BS.record("D-SPOTLED-P", "clean_holdout", "inconclusive",
              {"checks": sp["checks"], "coins_both_legs": sp["coins_both_legs"], "coins_spot_only": sp["coins_spot_only"],
               "coins_with_mark_and_index_2027": sp["premium"]["coins_with_mark_and_index_2027"], "coins_with_mark_2027": sp["premium"]["coins_with_mark_2027"],
               "totals": sp["totals"], "uptime_full_days": sp["uptime_full_days"], "units": sp["units"], "power": sp["power"],
               "outcome_computed": False, "descriptive": True, "tier3a": False, "premise_commit": "6d344fa", "registered_commit": "5f49ed8"},
              "SPOTLED premise: collectors exist and accrue; the mark / index premium leg exists for 3 of 20 coins; DIR-SPOTLED-F not registered",
              data="data/research/tiershr/spotled/premise.json", programme="SPOTLED", version="spotled.v1", cap_dir=CAP)
    # ---------------------------------------------------------------- diary
    body = (
        "TIERSHR (IDEATION-27 programme 1) measured the tier haircut on BOOKX's streams at the nine unprinted origins 2010-07 .. "
        "2018-07 and replicated BKTIER's primary there. Premise e503bb8 (committed alone), registration 5f49ed8, ledger b1843a8; run "
        "code frozen at e503bb8.\n\n"
        f"MEC-TIER-SHRINK-1218: b = {p['b']:.3f} (per-origin slopes {min(p['b_T']):.2f} .. {max(p['b_T']):.2f}); upper line {L['upper']:.3f} "
        f"(family-clustered bootstrap) < 0.50: SUPPORTS (margin {C.BOUND - L['upper']:.3f}). Haircut 1 - b = {p['haircut']:.2f} with band "
        f"{p['haircut_band'][0]:.2f} .. {p['haircut_band'][1]:.2f}. Arms agree: IS t-stat b {m['arms']['is_tstat']['b']:.2f}, 6m {m['arms']['fwd_6m']['b']:.2f}, "
        f"24m {m['arms']['fwd_24m']['b']:.2f}, TRENDSR {m['arms']['family_TRENDSR']['b']:.2f}, COTX {m['arms']['family_COTX']['b']:.2f}, XTA "
        f"{m['arms']['family_XTA']['b']:.2f}. The 115 tier-selected streams averaged IS Sharpe {m['arms']['tier_selected']['mean_is_sr']:.2f} and "
        f"forward {m['arms']['tier_selected']['mean_fwd_sr']:.2f}.\n\n"
        f"REP-BOOKTIER-1218: D {q['D']:.3f} vs q975 line {q['lines']['hi']:.3f}; selected book pooled forward Sharpe {q['sr_S_pooled']:.2f}: "
        "INCONCLUSIVE (BKTIER's support does not replicate; the family-mix centre alone is about +0.28). PH-TIERSTRICT-1218 not run "
        "(power gate 0.20 < 0.25).\n\n"
        "Reading: at the tier's one-year horizon about four fifths of a BOOKX stream's IS Sharpe does not carry forward, and "
        "the streams the tier admits carried none of it on 2010-18. Families were designed with hindsight (2026-11/12), so the true "
        "haircut on new streams is likely larger. Sizing is the user's decision; nothing applied. Reports "
        "research/reports/tiershr_premise_2027-01-02.md and tiershr_2027-01-02.md.\n\n"
        "Mistakes fixed before registration: the first time-block width blew up to 1e13 (float residue: demeaned constant "
        "columns scored huge Sharpes; a 1e-10 sd floor fixed it); BKTIER's q95 line over-supported in common-drift worlds (6.5 %), "
        "so REP registered q975. One exploration job waited 11 minutes in the governor queue and was stopped by its owner before "
        "admission (nothing ran).")
    BS.diary("result", "TIERSHR: about 80 % of a tier stream's IS Sharpe is haircut at one year; BKTIER's primary does not replicate on 2010-18",
             body, hyps=["MEC-TIER-SHRINK-1218", "REP-BOOKTIER-1218", "PH-TIERSTRICT-1218", "D-TIERSHR-P", "D-TIERSTRICT-POWER"],
             tags=("TIERSHR",), cap_dir=CAP)
    body2 = (
        "STEP 0 of the TIERSHR agent: DIR-SPOTLED-F (IDEATION-27 programme 7) had to be registered before 2027-01-04 or move to "
        "2027-02-01 .. 07-31. D-SPOTLED-P (premise 6d344fa) found that the spot and perp flow collectors exist and accrue (flow_1m "
        "20 spot coins, 18 with a linear leg; flow_3s into 2027-01-02; event_ts ms UTC; 26 of 54 full days per coin), but the "
        "spec's perp-premium leg log(mark / index, 1h) exists for only BTC, ETH and XAUT: the index collector holds 18 mostly "
        "TradFi symbols. The statistic cannot be computed on the spec's coin list, so DIR-SPOTLED-F was NOT registered (the "
        "launch brief: do not register when the collectors it needs do not exist). Power x 0.5 is at most about 0.10 in every "
        "design. Options for the user: let it lapse; register for 2027-02-01 .. 07-31 with a premium from flow_1m mids (perp / "
        "Bybit spot); or extend the index collector. Also observed: the flow_1m rollup (daily_ops) has waited on the governor since "
        "08:20 UTC for a 2,500 MB heavy slot (needs about 4,000 MB free; free RAM stays near 2-2.8 GB). Research jobs ran at 700 MB "
        "light meanwhile, since holding them would not have admitted it.")
    BS.diary("decision", "SPOTLED: DIR-SPOTLED-F not registered (premium leg missing for 17 of 20 coins); flow_1m rollup starved", body2,
             hyps=["D-SPOTLED-P"], tags=("SPOTLED", "TIERSHR"), cap_dir=CAP)
    print("recorded; FORECAST", nF, "TREND", nT, "PROGRAM", nP)


if __name__ == "__main__":
    main()
