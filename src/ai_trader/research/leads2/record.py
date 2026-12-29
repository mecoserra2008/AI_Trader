"""LEADS2 result rows (research/hypotheses_results.jsonl via hypotheses.record) and their copies in
data/research/leads2/result_rows.jsonl (so the commit can stage exactly these lines). Verdicts per the registered STD rule.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.leads2.record
"""

from __future__ import annotations

import json

from ai_trader.research.leads2 import common as C

PRIORS = {"H-L2-R9T": 0.040, "H-L2-R9F": 0.049, "H-L2-AGE-RV": 0.100, "H-L2-AGE-B": 0.083, "H-L2-XVS": 0.117, "H-L2-XVD": 0.133}
REG = "5338194"


def _rec(hid: str, seg: str, verdict: str, metrics: dict, note: str) -> dict:
    from ai_trader.research import hypotheses as H

    m = {"programme": "LEADS-2", "registered": REG, "tier3a": False, "prior": PRIORS.get(hid), **metrics}
    row = H.record(hid, seg, verdict, C.jsonable(m), note=note, data="data/research/leads2/")
    with C.guard(C.OUT / "result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def verdicts() -> dict:
    """All verdicts and multiple-testing numbers, computed from the saved outputs (no recording)."""
    from ai_trader.research import ledger

    r9 = C.load("r9t.json")
    ag = C.load("age.json")
    xv = C.load("xvs.json")
    out = {}
    # ---- H-L2-R9T: Holm over {R9T, R9F}; R9F unread -> p = 1
    seg = {}
    for s in ("llm_in_sample", "clean_holdout"):
        m = r9[s]["main"]
        hp = C.holm({"R9T": m["p_gt"], "R9F": 1.0})["R9T"]
        seg[s] = {"mean_x": m["mean"], "t": m["t"], "p_raw": m["p_gt"], "p_opp": m["p_lt"], "p_holm": hp, "dates": m["dates"],
                  "exits": m["exits"], "down_share": m["down_share"], "est_ok": m["mean"] > 0}
    v_is = C.seg_verdict(seg["llm_in_sample"]["est_ok"], seg["llm_in_sample"]["p_holm"], seg["llm_in_sample"]["p_opp"],
                         seg["llm_in_sample"]["mean_x"] < 0)
    v_ho = C.ho_verdict(v_is, seg["clean_holdout"]["est_ok"], seg["clean_holdout"]["p_holm"], seg["clean_holdout"]["p_opp"],
                        seg["clean_holdout"]["mean_x"] < 0)
    out["H-L2-R9T"] = {"llm_in_sample": v_is, "clean_holdout": v_ho, "overall": C.overall(v_is, v_ho), "seg": seg}
    # ---- L2-AGE: Holm over {RV, B} per segment
    for s in ("llm_in_sample", "clean_holdout"):
        prv, pb = ag["rv"][s]["dm"]["p_gt"], ag["beta"][s]["dm"]["p_gt"]
        hh = C.holm({"RV": prv, "B": pb})
        for hid, key, hk in (("H-L2-AGE-RV", "rv", "RV"), ("H-L2-AGE-B", "beta", "B")):
            dm = ag[key][s]["dm"]
            md = dm["mean_d"]
            est_ok = md is not None and md > 0
            v = C.seg_verdict(est_ok, hh[hk] if dm["p_gt"] is not None else None, dm["p_lt"], md is not None and md < 0)
            out.setdefault(hid, {"seg": {}})
            out[hid]["seg"][s] = {"mean_d": md, "t_hln": dm["t_hln"], "p_raw": dm["p_gt"], "p_opp": dm["p_lt"],
                                  "p_holm": hh[hk] if dm["p_gt"] is not None else None, "weeks": ag[key][s]["weeks"],
                                  "coin_weeks": ag[key][s]["coin_weeks"], "coins": ag[key][s]["coins"], "verdict_raw": v}
    for hid in ("H-L2-AGE-RV", "H-L2-AGE-B"):
        a = out[hid]["seg"]
        v_is = a["llm_in_sample"]["verdict_raw"]
        x = a["clean_holdout"]
        v_ho = C.ho_verdict(v_is, x["mean_d"] is not None and x["mean_d"] > 0, x["p_holm"], x["p_opp"],
                            x["mean_d"] is not None and x["mean_d"] < 0) if x["weeks"] else "inconclusive"
        out[hid].update({"llm_in_sample": v_is, "clean_holdout": v_ho, "overall": C.overall(v_is, v_ho)})
    # ---- H-L2-XVS
    seg = {}
    for s in ("llm_in_sample", "clean_holdout"):
        m = xv[s]["main"]
        seg[s] = {k: m.get(k) for k in ("beta", "se", "t", "hr", "p_gt", "p_lt", "G", "rows", "origins", "events", "event_rows",
                                         "exposed_rows", "exposed_syms", "exposed_event_rows", "exposed_event_syms", "rate_exposed",
                                         "rate_unexposed")}
        seg[s]["est_ok"] = m["beta"] is not None and m["beta"] > 0 and m["hr"] >= 2.0
    a, b = seg["llm_in_sample"], seg["clean_holdout"]
    v_is = C.seg_verdict(a["est_ok"], a["p_gt"], a["p_lt"], a["beta"] is not None and a["beta"] < 0)
    v_ho = C.ho_verdict(v_is, b["est_ok"], b["p_gt"], b["p_lt"], b["beta"] is not None and b["beta"] < 0)
    out["H-L2-XVS"] = {"llm_in_sample": v_is, "clean_holdout": v_ho, "overall": C.overall(v_is, v_ho), "seg": seg}
    # ---- multiple testing
    done = ledger.first_result_dates()
    mine = ("H-L2-R9T", "H-L2-AGE-RV", "H-L2-AGE-B", "H-L2-XVS")
    add_f = sum(1 for k in mine if k not in done)          # this block's tested FORECAST ids, counted once
    add_p = add_f + (0 if "D-LEADS2-0" in done else 1)
    nf = ledger.n_trials("FORECAST") + add_f
    npg = ledger.n_trials("PROGRAM") + add_p
    is_p = {"H-L2-R9T": out["H-L2-R9T"]["seg"]["llm_in_sample"]["p_raw"], "H-L2-AGE-RV": out["H-L2-AGE-RV"]["seg"]["llm_in_sample"]["p_raw"],
            "H-L2-AGE-B": out["H-L2-AGE-B"]["seg"]["llm_in_sample"]["p_raw"], "H-L2-XVS": out["H-L2-XVS"]["seg"]["llm_in_sample"]["p_gt"]}
    out["multiple_testing"] = {"n_forecast": nf, "n_program": npg, "block_holm_is_information": C.holm(is_p),
                               "sidak_forecast_is": {k: C.sidak(v, nf) for k, v in is_p.items()},
                               "sidak_program_is": {k: C.sidak(v, npg) for k, v in is_p.items()}}
    return out


def run() -> dict:
    V = verdicts()
    d0 = {p: C.load(f"d0_{p}.json") for p in ("fpt8", "armf", "life", "futures", "bn1h")}
    r9, ag, xv = C.load("r9t.json"), C.load("age.json"), C.load("xvs.json")
    mt = V["multiple_testing"]
    rows = []
    # D-LEADS2-0
    fut = d0["futures"]
    rows.append(_rec("D-LEADS2-0", "pooled", "inconclusive", {
        "descriptive": True,
        "a_fpt8_exit_counts": {**d0["fpt8"]["got"], "max_abs_diff": d0["fpt8"]["max_abs_diff"], "pass": d0["fpt8"]["pass"]},
        "b1_armf_inputs_vs_fpt_forward": d0["armf"]["b1_vs_fpt_forward_feed"],
        "b2_armf_cells_vs_panel_ho": d0["armf"]["b2_cells_vs_panel_ho"],
        "b3_c0_vs_lake": {k: d0["armf"]["b3_c0_vs_lake"][k] for k in ("n", "max_abs_diff", "pass")},
        "c_life2_reproduction": {k: d0["life"]["life2_reproduction"][k] for k in ("max_abs_diff", "pass")},
        "c_lake_spot_checks": d0["life"]["lake_spot_checks"],
        "c_exposure_assertions": xv["data"]["exposure_assertions"],
        "d_futures_truncation": {"n": fut["n"], "cell_match": fut["cell_match"], "max_sig_rel": fut["max_sig_rel"],
                                 "pass_cells": fut["cell_match"] == fut["n"], "sigma_exact": int(sum(r["sig_rel"] == 0 for r in fut["rows"])),
                                 "explained": "2 sigma mismatches (0.05 %, 0.8 %) from trendsr roll_frame's window edge effect on truncated series"},
        "d_bn1h_truncation": {"n": d0["bn1h"]["n"], "pass": d0["bn1h"]["pass"]},
        "counts": {"r9t_states": r9["states"], "age_is_listings": len(ag["samples"]["is"]), "age_ho_listings": len(ag["samples"]["ho"]),
                   "xvs": xv["data"]}},
        "All reproductions exact; truncation PIT passes for cells (14/14) and bn1h features (12/12); 2 futures sigma mismatches explained by the roll-rule edge effect."))
    # R9T
    v = V["H-L2-R9T"]
    for s in ("llm_in_sample", "clean_holdout"):
        x = r9[s]
        rows.append(_rec("H-L2-R9T", s, v[s], {
            **v["seg"][s], "overall": v["overall"], "nw_lag": 10,
            "per_pair": x["main"]["per_pair"], "codes": x["main"]["codes"],
            "info_per_day_share_stat": x["main"]["per_day_mean_share_diff"],
            "ohlc_sensitivity": {k: x["ohlc_sensitivity"][k] for k in ("mean", "t", "p_gt", "down_share")},
            "by_h": x["by_h"], "by_class": x["by_class"], "drop_top_date": x["drop_top_date"],
            "sidak_forecast": C.sidak(v["seg"][s]["p_raw"], mt["n_forecast"]), "n_forecast": mt["n_forecast"],
            "sidak_program": C.sidak(v["seg"][s]["p_raw"], mt["n_program"]), "n_program": mt["n_program"]},
            f"exit-weighted down share {v['seg'][s]['down_share']:.3f}, t {v['seg'][s]['t']:.2f}, raw p {v['seg'][s]['p_raw']:.3g}, "
            f"Holm (R9F at p = 1) {v['seg'][s]['p_holm']:.3g}; overall {v['overall']}"))
    # AGE
    for hid, key in (("H-L2-AGE-RV", "rv"), ("H-L2-AGE-B", "beta")):
        v = V[hid]
        for s in ("llm_in_sample", "clean_holdout"):
            x = ag[key][s]
            extra = {k: x[k] for k in x if k in ("mean_qlike", "mse", "mean_w", "mean_w0", "share_har", "info_vs_own_dm",
                                                  "info_vs_roll_dm", "mean_c_lnage", "mean_slope_shr")}
            sens = {k: {"weeks": x[k]["weeks"], "mean_d": x[k]["dm"]["mean_d"], "t_hln": x[k]["dm"]["t_hln"], "p_gt": x[k]["dm"]["p_gt"]}
                    for k in x if k.startswith(("cohort", "S1", "S2"))}
            note = ("no clean_holdout data: all three bn1h listings from 2026-07 trade bases in LIFE's young sample"
                    if not x["weeks"] else f"mean d {v['seg'][s]['mean_d']:.4g}, HLN t {v['seg'][s]['t_hln']:.2f}, raw p {v['seg'][s]['p_raw']:.3g}, "
                    f"opp p {v['seg'][s]['p_opp']:.3g}, Holm {v['seg'][s]['p_holm']:.3g}; overall {v['overall']}")
            rows.append(_rec(hid, s, v[s], {**{k: vv for k, vv in v["seg"][s].items() if k != "verdict_raw"}, "overall": v["overall"],
                                            **extra, "sensitivities_information": sens,
                                            "sidak_forecast": C.sidak(v["seg"][s]["p_raw"], mt["n_forecast"]) if v["seg"][s]["p_raw"] is not None else None,
                                            "n_forecast": mt["n_forecast"]}, note))
    # XVS
    v = V["H-L2-XVS"]
    for s in ("llm_in_sample", "clean_holdout"):
        x = xv[s]
        sens = {k: {kk: x[k].get(kk) for kk in ("hr", "t", "p_gt", "exposed_event_syms", "events", "rows")} for k in x if k != "main"}
        rows.append(_rec("H-L2-XVS", s, v[s], {**v["seg"][s], "overall": v["overall"], "sensitivities_information": sens,
                                               "sidak_forecast": C.sidak(v["seg"][s]["p_gt"], mt["n_forecast"]), "n_forecast": mt["n_forecast"]},
                         f"HR {v['seg'][s]['hr']:.2f}, t {v['seg'][s]['t']:.2f} (G {v['seg'][s]['G']}), p {v['seg'][s]['p_gt']:.3g}; "
                         f"{v['seg'][s]['exposed_event_syms']} exposed-and-noticed symbols; overall {v['overall']}"))
    C.save("verdicts.json", V)
    return {"rows": len(rows), "verdicts": {k: (v.get("llm_in_sample"), v.get("clean_holdout"), v.get("overall")) for k, v in V.items()
                                            if k.startswith("H-")}, "multiple_testing": mt}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "dry":
        V = verdicts()
        print(json.dumps(C.jsonable({k: (v.get("llm_in_sample"), v.get("clean_holdout"), v.get("overall")) if k.startswith("H-") else v
                                     for k, v in V.items()}), indent=1, default=str))
    else:
        print(json.dumps(C.jsonable(run()), indent=1, default=str))
