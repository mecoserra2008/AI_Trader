"""OPTW3 result rows (research/hypotheses_results.jsonl format): one IS and one HO row per registered id with the block verdict and
per-segment metrics, written through optw3.journal.record (which keeps a byte-exact copy in data/research/optw3/result_rows.jsonl).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw3.record
"""

from __future__ import annotations

import json

from ai_trader.research.optw3 import analyse as A
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import journal as J

DATA = "data/research/optw3 (o4_*, o7_*, o8_*, o9_*, o10_* parquet; results_*.json); research/reports/optw3_2026-12-27.md"
NOTE = "registered in block OPTW3 (draft research/hypotheses_pending/OPTW3.yaml, registry commit d1ce55f) before any statistic"
U_W = "weekly net P&L in % of CAP (USD 250k per coin), pooled = mean over coins live; NW lag 4 one-sided; execution hierarchy (real prints in the tick window, else calibrated quoted-spread model)"
U_B = "Delta annualised Sharpe (or registered book metric) vs Book v1c; paired stationary bootstrap block 10, 2,000"


def R(name: str) -> dict:
    return json.loads((CM.OUT / f"results_{name}.json").read_text(encoding="utf-8"))


def seg(st: dict, s: str) -> dict:
    x = (st or {}).get(s, {}) or {}
    return {k: x.get(k) for k in ("n", "mean", "t", "p", "p_neg", "sharpe", "n_nonzero") if k in x}


def add(hid: str, verdict: str, is_m: dict, ho_m: dict, extra: dict | None = None, units: str = U_W) -> None:
    for s, m in (("llm_in_sample", is_m), ("clean_holdout", ho_m)):
        J.record(hid, s, verdict, A.clean({**m, **(extra or {}), "units": units}), note=NOTE, data=DATA)


def bk_metrics(bt: dict, s: str) -> dict:
    x = bt.get(s, {})
    return {"wf_delta": x.get("wf", {}).get("delta"), "wf_p_le0": x.get("wf", {}).get("p_le0"), "static_delta": x.get("static", {}).get("delta"),
            "static_p_le0": x.get("static", {}).get("p_le0"), "sharpe_v1c": x.get("sharpe_v1c"), "on_share": x.get("on_share"), "stream_ret": x.get("stream_ret")}


def bk_extra(bt: dict) -> dict:
    return {"gates_on": [g for g, v in bt.get("gates", {}).items() if v], "corr": bt.get("corr"), "corr_dd_days": bt.get("corr_dd_days"),
            "corr_lower_tail": bt.get("corr_lower_tail")}


def bk_verdict(bt: dict) -> str:
    return A.book_rule(bt["IS"]["wf"], bt["HO"]["wf"])["verdict"] if "HO" in bt else "inconclusive"


def main() -> None:
    o4, o7, o8, o9, o10 = R("o4"), R("o7"), R("o8"), R("o9"), R("o10")
    n = A.N_TRIALS
    # ---------------- O4
    p = o4["H-OPTW3-4a"]
    add("H-OPTW3-4a", p["verdict"]["verdict"], {"vol_pts_per_tranche": seg(p["stats_volpts"], "IS"), "pct_cap": seg(p["stats_pct_cap"], "IS")},
        {"vol_pts_per_tranche": seg(p["stats_volpts"], "HO"), "pct_cap": seg(p["stats_pct_cap"], "HO")},
        {"components_mean_pct_cap": p["components_mean_pct_cap"], "per_year_volpts": p["per_year_volpts"],
         "reading": "gross at mid EXCLUDES hedge funding; the long-RR hedge receives ~+0.22 % of CAP funding per tranche, offsetting the -0.21 % gross: the measured 'payment' is a forward/basis-vs-funding effect, not a put-skew premium"},
        "always-on long 25-delta RR (= short put minus short call), 35 d, BAND10 maker hedge at zero cost: gross P&L per vol pt of book vega (and % of CAP)")
    for hid in ("H-OPTW3-4", "H-OPTW3-4b", "H-OPTW3-4c", "H-OPTW3-4d"):
        r = o4[hid]
        add(hid, r["verdict"]["verdict"], {**seg(r["stats"], "IS"), "all_model": seg(r["stats_all_model"], "IS"), "active_weeks": r["active_weeks"]["IS"]},
            {**seg(r["stats"], "HO"), "all_model": seg(r["stats_all_model"], "HO"), "active_weeks": r["active_weeks"]["HO"]},
            {"tier_3a": r["verdict"]["tier_3a"], "placebo_sign_p": r["placebo"]["sign"].get("p"), "placebo_shift_p": r["placebo"]["shift"].get("p"),
             "dsr": r["dsr"].get("dsr"), "dsr_N": n, "decomposition": r["decomposition"]})
    add("D-OPTW3-4n", "inconclusive", {k: seg(v, "IS") for k, v in o4["neighbourhood"].items()}, {k: seg(v, "HO") for k, v in o4["neighbourhood"].items()},
        {"descriptive": True, "bh_q": o4["neighbourhood_bh_q"], "persistence_ar1": o4["persistence_ar1"], "coverage": o4["coverage"]})
    bt = o4["book"]["H-OPTW3-4"]
    add("H-OPTW3-4bk", bk_verdict(bt), bk_metrics(bt, "IS"), bk_metrics(bt, "HO"), bk_extra(bt), U_B)
    # ---------------- O7
    r = o7["H-OPTW3-7"]
    add("H-OPTW3-7", r["verdict"]["verdict"], {**seg(r["stats_x_diff"], "IS"), "strike_placebo": r["strike_placebo"].get("IS")},
        {**seg(r["stats_x_diff"], "HO"), "strike_placebo": r["strike_placebo"].get("HO")},
        {"per_coin": r["per_coin"], "fri_mean_x": r["fri_mean_x"], "thu_mean_x": r["thu_mean_x"],
         "flaw": "Thursday control not point in time for Thursday: K* uses volume up to Friday 00:00 (incl. Thursday's trading), so Thursday shows convergence by construction; the positive statistic is NOT evidence of an anti-pin (diary mistake 2026-12-27). Post-hoc Friday-only diffusion null: no pin (results_o7_posthoc.json)"},
        "x(Fri) - x(Thu), x = (|ln S_set/K*| - |ln S_00/K*|) / s8, weekly pooled; verdict on the sign-reversed series (pin = negative)")
    t = o7["H-OPTW3-7b"]["test"]
    add("H-OPTW3-7b", o7["H-OPTW3-7b"]["verdict"]["verdict"], t.get("IS", {}), t.get("HO", {}), {}, "monthly minus other Fridays of the weekly x(Fri) - x(Thu); Welch t one-sided")
    add("H-OPTW3-7c", o7["H-OPTW3-7c"]["verdict"]["verdict"], seg(o7["H-OPTW3-7c"]["stats"], "IS"), seg(o7["H-OPTW3-7c"]["stats"], "HO"), {},
        "ln RV(07-08) - ln median RV(00-07), Friday minus Sat-Thu mean, weekly; verdict on the sign-reversed series (suppression = negative)")
    add("H-OPTW3-7d", o7["H-OPTW3-7d"]["verdict"]["verdict"], seg(o7["H-OPTW3-7d"]["stats"], "IS"), seg(o7["H-OPTW3-7d"]["stats"], "HO"), {},
        "ln RV(08-09) - ln RV(07-08), Friday minus Sat-Thu mean, weekly")
    m = o7["H-OPTW3-7m"]
    add("H-OPTW3-7m", m["verdict"]["verdict"], {**seg(m["primary"]["tick"]["hier"], "IS"), "all_model": seg(m["primary"]["tick"]["model"], "IS"),
                                                 "gross_mid": seg(m["primary"]["tick"]["gross_mid"], "IS")},
        {**seg(m["primary"]["tick"]["hier"], "HO"), "all_model": seg(m["primary"]["tick"]["model"], "HO"), "gross_mid": seg(m["primary"]["tick"]["gross_mid"], "HO")},
        {"tick_window_only": True, "model_era_2020_2024_info": seg(m["primary"]["model_era"]["hier"], "IS"), "both_legs_print_share": m["primary"]["tick"]["print_both_share"],
         "thursday_same_rules_atm": {s: seg(m["thursday_same_rules_atm"]["tick"]["hier"], s) for s in ("IS", "HO")}},
        "net P&L per Friday in % of CAP (short 8 h straddle, 1 coin per CAP-coin per leg, BAND10 maker hedge), pooled over coins; NW lag 4")
    nb = o7["D-OPTW3-7n"]
    add("D-OPTW3-7n", "inconclusive", {"pin": {k: seg(v["stats"], "IS") for k, v in nb["pin_variants"].items()},
                                        "monetisation": {k: seg(v["tick"]["hier"], "IS") for k, v in nb["monetisation_cells"].items()}},
        {"pin": {k: seg(v["stats"], "HO") for k, v in nb["pin_variants"].items()}, "monetisation": {k: seg(v["tick"]["hier"], "HO") for k, v in nb["monetisation_cells"].items()}},
        {"descriptive": True, "bh_q_monetisation": nb["mon_bh_q"]}, "as the parent ids")
    bt = o7["book"]["7m"]
    add("H-OPTW3-7bk", bk_verdict(bt), bk_metrics(bt, "IS"), bk_metrics(bt, "HO"), bk_extra(bt), U_B)
    # ---------------- O8
    r = o8["H-OPTW3-8"]
    b = r["book"]
    add("H-OPTW3-8", r["verdict"]["verdict"],
        {"sharpe_opt": b["llm_in_sample"]["alt"]["sharpe"], "sharpe_perp": b["llm_in_sample"]["base"]["sharpe"], "diff": b["llm_in_sample"]["diff"],
         "dd_diff": b["llm_in_sample"]["dd_diff"]["diff"], "es5_diff": b["llm_in_sample"]["es5_diff"]["diff"], "all_model_diff": r["book_all_model"]["llm_in_sample"]["diff"]["diff"]},
        {"sharpe_opt": b["clean_holdout"]["alt"]["sharpe"], "sharpe_perp": b["clean_holdout"]["base"]["sharpe"], "diff": b["clean_holdout"]["diff"],
         "dd_diff": b["clean_holdout"]["dd_diff"]["diff"], "es5_diff": b["clean_holdout"]["es5_diff"]["diff"], "all_model_diff": r["book_all_model"]["clean_holdout"]["diff"]["diff"]},
        {"placebo_random_sign_p": r["placebo"]["p"], "placebo_reps": r["placebo"]["reps"], "info": r["info"], "IS_start": "2021-07-01",
         "perp_rewalk_vs_official_v1c_corr": o8["corr_perp_rewalk_vs_official_v1c"], "coverage": o8["coverage"],
         "note_eth": "ETH options only from 2024-11-22: earlier ETH trades stay perps in both books"},
        "Sharpe(v1c with spec A BTC/ETH as ATM/25-delta vertical spreads, >= 28 d) - Sharpe(v1c with the A0 perp re-walk); paired stationary bootstrap")
    r = o8["H-OPTW3-8b"]
    add("H-OPTW3-8b", r["verdict"]["verdict"], {**r["stats"]["IS"], **{k: r["detail"]["IS"].get(k) for k in ("mean_R_opt", "mean_R_perp", "median", "all_model_mean_diff", "weeks")}},
        {**r["stats"]["HO"], **{k: r["detail"]["HO"].get(k) for k in ("mean_R_opt", "mean_R_perp", "median", "all_model_mean_diff", "weeks")}}, {},
        "R(option spread) - R(perp) per trade, week-clustered t")
    r = o8["H-OPTW3-8c"]
    add("H-OPTW3-8c", r["verdict"]["verdict"], {"trade_cvar10": r["trade_cvar10"].get("IS"), "book_es5": r["book_es5"]["IS"]},
        {"trade_cvar10": r["trade_cvar10"].get("HO"), "book_es5": r["book_es5"]["HO"]}, {}, "CVaR10 of trade R (option - perp) and daily ES5 of the two v1c versions")
    nb = o8["D-OPTW3-8n"]
    add("D-OPTW3-8n", "inconclusive", {k: {"book": v["book_sharpe_diff"]["llm_in_sample"], "trade": v["trade"]["IS"]} for k, v in nb.items()},
        {k: {"book": v["book_sharpe_diff"]["clean_holdout"], "trade": v["trade"]["HO"]} for k, v in nb.items()}, {"descriptive": True, "bh_q": o8["D-OPTW3-8n_bh_q"]},
        "as H-OPTW3-8 / 8b per cell")
    # ---------------- O9
    def o9m(x: dict, s: str) -> dict:
        y = x[s]
        return {"ratio": y["ratio"], "calmar": y["calmar"], "sharpe": y["sharpe"], "ratio_overlay": y["ratio_overlay"], "ratio_v1c": y["ratio_v1c"],
                "hedge_mean_ann": y["hedge_mean_ann"], "size_cut_k": y["size_cut_k"], "overlay_vs_cut": y["overlay_vs_cut"], "corr_hedge_v1c": y["corr_hedge_v1c"]}
    for hid in ("H-OPTW3-9", "H-OPTW3-9c", "H-OPTW3-9d"):
        x = o9[hid]
        add(hid, x["verdict"]["verdict"], o9m(x, "IS"), o9m(x, "HO"), {"timing_placebo": x["IS"].get("timing_placebo"), "budget_bp_per_week": 2,
                                                                       "all_model": o9[hid].get("all_model")},
            "Delta (mean / |ES5|) of daily v1c + hedge stream vs v1c (= vs a cost-equivalent size cut); paired stationary bootstrap")
    x = o9["H-OPTW3-9b"]
    add("H-OPTW3-9b", x["verdict"]["verdict"], x["IS"], x["HO"], {}, "Delta Calmar (CAGR / |max DD|), v1c + P1 vs v1c")
    add("D-OPTW3-9n", "inconclusive", {k: v["IS"] for k, v in o9["neighbourhood"].items()}, {k: v["HO"] for k, v in o9["neighbourhood"].items()},
        {"descriptive": True, "bh_q": o9["neighbourhood_bh_q"], "v1c_dd_info": o9["v1c_dd_info"], "coverage": o9["coverage"]}, "as H-OPTW3-9 per cell")
    # ---------------- O10
    r = o10["H-OPTW3-10"]
    add("H-OPTW3-10", r["verdict"]["verdict"], {**seg(r["stats"], "IS"), "all_model": seg(r["stats_all_model"], "IS")},
        {**seg(r["stats"], "HO"), "all_model": seg(r["stats_all_model"], "HO")}, {"dsr": r["dsr"].get("dsr"), "dsr_N": n, "per_year": r["per_year"]},
        "weekly covered-call overlay P&L in % of notional (BTC 25-delta 7 d short call), NW lag 4")
    r = o10["H-OPTW3-10a"]
    add("H-OPTW3-10a", r["verdict"]["verdict"], {**seg(r["stats_pooled_call_put"], "IS"), "call": seg(r["call"], "IS"), "put": seg(r["put"], "IS")},
        {**seg(r["stats_pooled_call_put"], "HO"), "call": seg(r["call"], "HO"), "put": seg(r["put"], "HO")},
        {"cells_7d": {k: {s: seg(v, s) for s in ("IS", "HO")} for k, v in r["cells_7d"].items()}}, "gross (mid, no costs) premium - payoff, % of notional per entry week")
    r = o10["H-OPTW3-10b"]
    add("H-OPTW3-10b", r["verdict"]["verdict"], r["sharpe_diff"]["IS"], r["sharpe_diff"]["HO"], {}, "Sharpe(CC weekly) - Sharpe(B&H weekly), paired stationary bootstrap block 4 weeks")
    r = o10["H-OPTW3-10c"]
    add("H-OPTW3-10c", r["verdict"]["verdict"], {**seg(r["stats"], "IS"), "all_model": seg(r["stats_all_model"], "IS"), "vs_bh": r["vs_bh_sharpe"].get("IS")},
        {**seg(r["stats"], "HO"), "all_model": seg(r["stats_all_model"], "HO"), "vs_bh": r["vs_bh_sharpe"].get("HO")}, {}, "weekly short-put overlay P&L in % of notional")
    g = o10["grid"]
    add("D-OPTW3-10n", "inconclusive", {k: {"overlay": seg(v["overlay"], "IS"), "vs_bh": v["vs_bh_sharpe"].get("IS", {}).get("diff")} for k, v in g.items()},
        {k: {"overlay": seg(v["overlay"], "HO"), "vs_bh": v["vs_bh_sharpe"].get("HO", {}).get("diff")} for k, v in g.items()},
        {"descriptive": True, "bh_q": o10["grid_bh_q"], "coverage": o10["coverage"]}, "as H-OPTW3-10 per cell")
    bt = o10["book"]["BTC_CC_25d_7"]
    add("H-OPTW3-10bk", bk_verdict(bt), bk_metrics(bt, "IS"), bk_metrics(bt, "HO"), {**bk_extra(bt), "volscaled": bk_metrics(o10["book_volscaled"]["BTC_CC_25d_7"], "IS")}, U_B)
    # ---------------- O6, ranking, coverage
    add("D-OPTW3-6", "inconclusive", {"data_blocked": True}, {"data_blocked": True},
        {"reason": "research/calendar holds only 2026-W46, W47, W52 (desk-written from 2026-11): no point-in-time event dates for 2021-2026; not tested",
         "option": "the FOMC schedule (research.fomcbase) is published in advance and could be used if the user widens the source"}, "n/a")
    bk = R("bk")["ranking"]
    add("H-OPTW3-BK", "inconclusive", {"ranking": [{k: x.get(k) for k in ("block", "stream", "wf_dSharpe_IS", "static_dSharpe_IS", "static_p_IS", "corr", "corr_dd_days")} for x in bk]},
        {"ranking": [{k: x.get(k) for k in ("block", "stream", "wf_dSharpe_HO", "static_dSharpe_HO")} for x in bk]}, {"descriptive": True}, U_B)
    cov = {"O4": o4["coverage"], "O9": o9["coverage"], "O10": o10["coverage"], "O8": o8["coverage"],
           "O7m_both_legs_print_share": o7["H-OPTW3-7m"]["primary"]["tick"]["print_both_share"]}
    add("D-OPTW3-0", "inconclusive", {"coverage": cov}, {"coverage": "see IS row (per segment keys inside)"}, {"descriptive": True}, "shares / medians")


if __name__ == "__main__":
    main()
