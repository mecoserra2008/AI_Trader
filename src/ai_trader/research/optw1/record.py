"""OPTW1 result rows (research/hypotheses_results.jsonl format): one IS and one HO row per hypothesis, from results.json and
robust.json. Writes data/research/optw1/result_rows.jsonl; the caller appends them to the registry results file.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.record
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.optw1.build import OUT

DATA = "data/research/optw1 (o12, o35, sig_o35, results.json, robust.json, streams.parquet, fills.json); research/reports/optw1_2026-12-24.md"
NOTE = "registered in block OPTW1 (draft research/hypotheses_pending/OPTW1.yaml; registry commit 421053d, draft 3abdcbc); section-3a rule on the pre-specified headline"
UNITS = "weekly net P&L, % of USD 250k book (flat weeks = 0), NW t lag 4"


def seg(st: dict, s: str) -> dict:
    x = st.get(s, {})
    return {k: x.get(k) for k in ("n", "mean", "t", "p", "sharpe")}


def main() -> int:
    R = json.loads((OUT / "results.json").read_text())
    RB = json.loads((OUT / "robust.json").read_text())
    H = R["hypotheses"]
    ts = datetime.now(UTC).isoformat()
    rows = []

    def add(hid: str, verdict: str, is_m: dict, ho_m: dict, extra: dict | None = None):
        for s, m in (("llm_in_sample", is_m), ("clean_holdout", ho_m)):
            rows.append({"ts": ts, "id": hid, "segment": s, "verdict": verdict, "metrics": {**m, **(extra or {}), "units": UNITS,
                                                                                               "dsr_N": R["N_dsr"]}, "data": DATA, "note": NOTE})

    c1 = H["H-OPTW1-1"]["cells"]
    add("H-OPTW1-1", "inconclusive",
        {c: {**seg(v["stats"], "IS"), "x15_mean": v["stats_x15"]["IS"]["mean"], "holm_is": v["holm_is"], "dsr": v["dsr"], "on_share": v["on_short"],
             "cell_verdict": v["tier"]["verdict"]} for c, v in c1.items()},
        {c: {**seg(v["stats"], "HO"), "x15_mean": v["stats_x15"]["HO"]["mean"], "cell_verdict": v["tier"]["verdict"]} for c, v in c1.items()},
        {"headline": "M2, demeaned, c 0.25, short-only, D24 taker hedge", "pbo_O1": R["pbo"]["O1"]["pbo"]})
    c2 = H["H-OPTW1-2"]["cells"]
    add("H-OPTW1-2", "inconclusive",
        {c: {"sharpe_diff_vs_always": v["boot"]["diff"], "p_le0": v["boot"]["p_le0"], "placebo_p": v["placebo"]["p"],
             "headline_sharpe": v["placebo"]["headline_is_sharpe"], "placebo_mean": v["placebo"]["placebo_mean"], "cell_verdict": v["verdict"]} for c, v in c2.items()},
        {c: {"sharpe_diff_vs_always": v["ho_sharpe_diff"], "mean_diff": v["ho_mean_diff"]} for c, v in c2.items()})
    h3 = H["H-OPTW1-3"]
    add("H-OPTW1-3", "inconclusive",
        {"trade": {c: {f: seg(v[f"{f}_minus_HAR"], "IS") for f in ("M2", "V2")} for c, v in h3["trade"].items()},
         "info_oos_r2_gain": {c: {f: x.get("oos_IS", {}).get("r2_gain") for f, x in v.items()} for c, v in h3["info"].items()},
         "info_dm_t": {c: {f: x.get("oos_IS", {}).get("dm_t") for f, x in v.items()} for c, v in h3["info"].items()},
         "counts": {"M2": h3["counts_M2"], "V2": h3["counts_V2"]}},
        {"trade": {c: {f: seg(v[f"{f}_minus_HAR"], "HO") for f in ("M2", "V2")} for c, v in h3["trade"].items()},
         "info_oos_r2_gain": {c: {f: x.get("oos_HO", {}).get("r2_gain") for f, x in v.items()} for c, v in h3["info"].items()}},
        {"verdict_M2": h3["verdict_M2"], "verdict_V2": h3["verdict_V2"]})
    c4 = H["H-OPTW1-4"]["cells"]
    add("H-OPTW1-4", "contradicts",
        {c: {**seg(v["stats"], "IS"), "cell_verdict": v["tier"]["verdict"], "n_long": v.get("n_long")} for c, v in c4.items()},
        {c: seg(v["stats"], "HO") for c, v in c4.items()}, {"cells_contradicting": [c for c, v in c4.items() if v["tier"]["contradicts"]]})
    for hid, key in (("H-OPTW1-5", "H-OPTW1-5"), ("H-OPTW1-8", "H-OPTW1-8")):
        w = H[key]["wf"]
        vv = w["verdict"]["verdict"]
        extra = {"pbo": H[key]["pbo"]["pbo"], "dsr": w["dsr"], "ho_pick": w["ho_pick"], "n_switches": w["n_switches"], "first_oos_week": w["first_oos_week"],
                 "per_year": w["per_year"], "tails": w["tails"]}
        if hid == "H-OPTW1-8":
            extra["post_hoc_eth_haircut_wf_IS"] = {k: seg(RB[k]["wf"]["stats"], "IS") for k in ("R1_eth_haircut_x1.0", "R1_eth_haircut_x1.5")}
            extra["post_hoc_ho_pick_x15"] = seg(RB["R2_G_E7_BAND10_MSKIP_x"], "IS")
            extra["post_hoc_wf_pnl_by_pick_pct"] = RB["R3_wf_contrib_pct"]
            extra["fragility"] = ("rests on SVI-modelled ETH prices; 51.1 of 54.6 cumulative %-pts come from always-on ETH (BAND25) picks, 2021-08 .. 2023-03, "
                                  "when SVI ran +1.7-2.5 vol pts rich vs BTC prints; with that gap applied to ETH the WF IS mean is +0.08 (p 0.20)")
        add(hid, vv, seg(w["stats"], "IS"), seg(w["stats"], "HO"), extra)
    c6 = H["H-OPTW1-6"]["cells"]
    add("H-OPTW1-6", "inconclusive",
        {c: {**seg(v["stats"], "IS"), "x15_mean": v["stats_x15"]["IS"]["mean"], "taker_mean": v["taker"]["IS"]["mean"], "dsr": v["dsr"],
             "cell_verdict": v["tier"]["verdict"], "tails": v["tails"]} for c, v in c6.items()},
        {c: {**seg(v["stats"], "HO"), "x15_mean": v["stats_x15"]["HO"]["mean"]} for c, v in c6.items()},
        {"holm_is": H["H-OPTW1-6"]["holm_is"], "fill_model_validation": json.loads((OUT / "fills.json").read_text())})
    h7 = H["H-OPTW1-7"]
    add("H-OPTW1-7", h7["verdict"], {c: seg(v, "IS") for c, v in h7["cells"].items()}, {c: seg(v, "HO") for c, v in h7["cells"].items()},
        {"n_pos_p15": h7["n_pos_p15"], "ho_pooled": h7["ho_pooled"], "maker_stats": {k: v for k, v in R["o2_maker"].items() if "D24" in k}})
    for hid in ("H-OPTW1-9", "H-OPTW1-10", "H-OPTW1-11"):
        cc = H[hid]["cells"]
        vs = {c: v["tier"]["verdict"] for c, v in cc.items()}
        verdict = "contradicts" if any(x == "contradicts" for x in vs.values()) and not any(x.startswith("supports") for x in vs.values()) else "inconclusive"
        add(hid, verdict, {c: {**seg(v["stats"], "IS"), "x15_mean": v["stats_x15"]["IS"]["mean"], "cell_verdict": v["tier"]["verdict"], "on": v["on"],
                               "per_year": v["per_year"]} for c, v in cc.items()},
            {c: seg(v["stats"], "HO") for c, v in cc.items()}, {"cell_verdicts": vs, "pbo_O3": R["pbo"]["O3"]["pbo"]})
    v12 = H["H-OPTW1-12"]["headline"]
    add("H-OPTW1-12", v12["tier"]["verdict"], {**seg(v12["stats"], "IS"), "x15_mean": v12["stats_x15"]["IS"]["mean"], "per_year": v12["per_year"]},
        seg(v12["stats"], "HO"), {"pbo_O5": R["pbo"]["O5"]["pbo"], "tails": v12["tails"], "o35_gap": R["o35_gap"]["O5_xa"]})
    h13 = H["H-OPTW1-13"]
    add("H-OPTW1-13", "inconclusive", {f: {**seg(h13[f]["wf"]["stats"], "IS"), "ho_pick": h13[f]["wf"]["ho_pick"], "pbo": h13[f]["pbo"]["pbo"]} for f in ("O3", "O5")},
        {f: seg(h13[f]["wf"]["stats"], "HO") for f in ("O3", "O5")})
    p = OUT / "result_rows.jsonl"
    p.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    print(len(rows), "rows ->", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
