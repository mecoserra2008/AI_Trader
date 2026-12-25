"""OPTW2 result rows (research/hypotheses_results.jsonl format), one IS and one HO row per hypothesis, from results.json,
fv_results.json and markout.json. Writes data/research/optw2/result_rows.jsonl; the caller appends them byte-exactly.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.record
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.optw2.surface import OUT

DATA = "data/research/optw2 (surface/, fv/, books/, perp/, results.json, fv_results.json, markout.json, streams.parquet); research/reports/optw2_2026-12-25.md"
NOTE = "registered in block OPTW2 (draft research/hypotheses_pending/OPTW2.yaml, registry commit 44f16a4); operational clarifications 1-3 in the 2026-12-25 diary, made before any statistic"
UNITS = "weekly net P&L in % of USD 250k per coin, pooled = mean over coins active that week; NW one-sided p"


def seg(st: dict, s: str) -> dict:
    x = st.get(s, {})
    return {k: x.get(k) for k in ("n", "mean", "t", "p", "p_neg", "sharpe") if k in x}


def main() -> int:
    R = json.loads((OUT / "results.json").read_text())
    FV = json.loads((OUT / "fv_results.json").read_text())
    MK = json.loads((OUT / "markout.json").read_text())
    V, B = R["variants"], R["book"]
    ts = datetime.now(UTC).isoformat()
    rows = []

    def add(hid, verdict, is_m, ho_m, extra=None, units=UNITS):
        for s, m in (("llm_in_sample", is_m), ("clean_holdout", ho_m)):
            rows.append({"ts": ts, "id": hid, "segment": s, "verdict": verdict,
                         "metrics": {**m, **(extra or {}), "units": units, "dsr_N": R["meta"]["n_trials_dsr"]}, "data": DATA, "note": NOTE})

    # ---------------- B
    b = FV["B123"]
    u_fv = "daily IV RMSE differences in vol pts (model X - model Y), pooled BTC+ETH by day, NW lag 5; one-sided for X - Y < 0"

    def fvm(key, col, s):
        x = b[key][col][s]
        return {"n": x.get("n"), "mean_diff_volpts": x.get("mean_diff"), "t_for_neg": x.get("t"), "p_for_neg": x.get("p")}

    add("H-OPTW2-B1", b["iv_mark|d1"]["bat_svi"]["verdict"], fvm("iv_mark|d1", "bat_svi", "IS"), fvm("iv_mark|d1", "bat_svi", "HO"),
        {"vwap_target_verdict": b["iv_vwap|d1"]["bat_svi"]["verdict"], "levels": b["iv_mark|d1"]["levels"]}, u_fv)
    v2 = {hz: b[f"iv_mark|{hz}"]["hes_svi"]["verdict"] for hz in ("h1", "d1")}
    add("H-OPTW2-B2", "supports" if all(v == "supports" for v in v2.values()) else ("contradicts" if all(v == "contradicts" for v in v2.values()) else "inconclusive"),
        {hz: fvm(f"iv_mark|{hz}", "hes_svi", "IS") for hz in ("h1", "d1")}, {hz: fvm(f"iv_mark|{hz}", "hes_svi", "HO") for hz in ("h1", "d1")},
        {"per_horizon_verdict": v2}, u_fv)
    v3 = {"bat_hes_h1": b["iv_mark|h1"]["bat_hes"]["verdict"], "bat_hes_d1": b["iv_mark|d1"]["bat_hes"]["verdict"], "bat_svi_h1": b["iv_mark|h1"]["bat_svi"]["verdict"]}
    add("H-OPTW2-B3", "supports" if all(v == "supports" for v in v3.values()) else ("contradicts" if all(v == "contradicts" for v in v3.values()) else "inconclusive"),
        {"bat_hes_h1": fvm("iv_mark|h1", "bat_hes", "IS"), "bat_hes_d1": fvm("iv_mark|d1", "bat_hes", "IS"), "bat_svi_h1": fvm("iv_mark|h1", "bat_svi", "IS")},
        {"bat_hes_h1": fvm("iv_mark|h1", "bat_hes", "HO"), "bat_hes_d1": fvm("iv_mark|d1", "bat_hes", "HO"), "bat_svi_h1": fvm("iv_mark|h1", "bat_svi", "HO")},
        {"per_comparison_verdict": v3}, u_fv)
    b4 = FV["B4"]
    add("H-OPTW2-B4", "inconclusive", {k: v.get("IS") for k, v in b4.items() if k != "fit_for_quoting"},
        {k: v.get("HO") for k, v in b4.items() if k != "fit_for_quoting"}, {"fit_for_quoting": b4["fit_for_quoting"], "descriptive": True}, "descriptive")
    b56 = FV["B56"]
    add("H-OPTW2-B5", "supports" if all(b56[m]["B5"]["verdict"] == "supports" for m in b56) else (
        "contradicts" if all(b56[m]["B5"]["verdict"] == "contradicts" for m in b56) else "inconclusive"),
        {m: seg(b56[m]["B5"]["stats_neg_slope"], "IS") for m in b56}, {m: seg(b56[m]["B5"]["stats_neg_slope"], "HO") for m in b56},
        {"per_model_verdict": {m: b56[m]["B5"]["verdict"] for m in b56}, "sign": "stats are for -slope (> 0 = reversion)"}, "daily Fama-MacBeth slopes, NW lag 5")
    v6 = {m: b56[m]["B6_taker"]["verdict"] for m in b56}
    add("H-OPTW2-B6", "supports" if any(v == "supports" for v in v6.values()) else ("contradicts" if all(v == "contradicts" for v in v6.values()) else "inconclusive"),
        {m: {"taker": seg(b56[m]["B6_taker"]["stats_bp"], "IS"), "maker_ev": seg(b56[m]["B6_maker"]["stats_bp"], "IS")} for m in b56},
        {m: {"taker": seg(b56[m]["B6_taker"]["stats_bp"], "HO"), "maker_ev": seg(b56[m]["B6_maker"]["stats_bp"], "HO")} for m in b56},
        {"per_model_taker_verdict": v6, "per_model_maker_verdict": {m: b56[m]["B6_maker"]["verdict"] for m in b56},
         "tier_3a": {m: b56[m]["B6_taker"]["tier_3a"] for m in b56}}, "daily mean net bp of underlying per qualifying instrument-day")
    add("H-OPTW2-B7", "inconclusive", FV["B7"], {}, {"descriptive": True}, "descriptive (bp, vol pts)")
    # ---------------- K
    ce = json.loads((OUT / "cost_eval.json").read_text())
    add("H-OPTW2-K1", "inconclusive", {"rolling_eval": ce}, {}, {"descriptive": True}, "median log error of ln(half / mid)")

    # ---------------- C / P
    def vrow(hid, ids, extra_ids=()):
        hv = {i: V[i] for i in ids if i in V}
        if not hv:
            return
        verd = [h["verdict"]["verdict"] for h in hv.values()]
        v = "supports" if all(x == "supports" for x in verd) else ("contradicts" if all(x == "contradicts" for x in verd) else "inconclusive")
        ism = {i: {**seg(h["stats"], "IS"), "tier_3a": h["verdict"]["tier_3a"], "cell_verdict": h["verdict"]["verdict"], "dsr": h.get("dsr"),
                   "bh_q": h.get("bh_q"), "placebo": {k: h.get("placebo", {}).get(k, {}).get("p") for k in ("sign", "shift")} if "placebo" in h else None,
                   "cv": seg(h["cv"], "IS") if "cv" in h else None, "per_coin": {c: seg(x, "IS") for c, x in h.get("per_coin", {}).items()}}
               for i, h in hv.items()}
        hom = {i: {**seg(h["stats"], "HO"), "cv": seg(h["cv"], "HO") if "cv" in h else None,
                   "per_coin": {c: seg(x, "HO") for c, x in h.get("per_coin", {}).items()}} for i, h in hv.items()}
        ex = {"decomposition": {i: h.get("decomp") for i, h in hv.items() if h.get("decomp")}, "tails": {i: h.get("tails") for i, h in hv.items() if h.get("tails")},
              "neighbourhood_3a": [k for k in extra_ids if k in V and V[k]["verdict"]["tier_3a"] and not V[k]["verdict"].get("tier_3a_nonheadline_bh_fail")]}
        add(hid, v, ism, hom, ex)

    fam_ids = lambda pre: [k for k in V if k.startswith(pre)]
    vrow("H-OPTW2-G1", ["G1|strangle25|BAND10-MCHASE"], fam_ids("G1|"))
    vrow("H-OPTW2-G1a", ["G1a|strangle25|BAND10-MCHASE"], fam_ids("G1a|"))
    gp = R["G1h_paired"]
    gk = [k for k in gp if k.startswith("gate|")]
    vv = [gp[k]["verdict"] for k in gk]
    vg = "supports" if any(gp[k]["verdict"] == "supports" and gp[k]["bh_q"] < 0.10 for k in gk) else ("contradicts" if all(x == "contradicts" for x in vv) else "inconclusive")
    add("H-OPTW2-G1h", vg, {k: {**seg(gp[k]["stats"], "IS"), "bh_q": gp[k]["bh_q"], "cell_verdict": gp[k]["verdict"], "n_common": gp[k]["n_common"]} for k in gp},
        {k: seg(gp[k]["stats"], "HO") for k in gp}, {"registered_cells": gk, "always_on_cells_information": [k for k in gp if k.startswith("always|")]},
        "paired tranche-level net(H) - net(08), % of CAP, pooled by entry week, NW lag 6")
    vrow("H-OPTW2-G2", ["G2S|b30|BAND10-MCHASE", "G2L|b30|BAND10-MCHASE", "G2C|b30|BAND10-MCHASE"], fam_ids("G2"))
    g3 = {i: V[i].get("decomp") for i in V if V[i].get("decomp")}
    nz = [i for i, d in g3.items() if d.get("IS", {}).get("eps_p2", 1) < 0.05]
    add("H-OPTW2-G3", "inconclusive", {i: d.get("IS") for i, d in g3.items()}, {i: d.get("HO") for i, d in g3.items()},
        {"books_with_nonzero_eps_mean_IS": nz, "rebal_per_week": {i: d.get("rebal_per_week") for i, d in g3.items()}}, "tranche-level eps, % of CAP, two-sided NW lag 6")
    vrow("H-OPTW2-V1", ["V1L|b30|BAND10-MCHASE", "V1S|b30|BAND10-MCHASE"], fam_ids("V1"))
    vrow("H-OPTW2-V2", ["V2|b30|BAND10-MCHASE"], fam_ids("V2"))
    vrow("H-OPTW2-V3", ["V3|b30|BAND10-MCHASE"], fam_ids("V3"))
    vrow("H-OPTW2-R1", ["R1L|35|BAND10-MCHASE", "R1S|35|BAND10-MCHASE"], fam_ids("R1"))
    vrow("H-OPTW2-R2", ["R2|35|BAND10-MCHASE"], fam_ids("R2"))
    vrow("H-OPTW2-W1", ["W1L|35|BAND10-MCHASE", "W1S|35|BAND10-MCHASE"], fam_ids("W1"))
    vrow("H-OPTW2-W2", ["W2|35|BAND10-MCHASE"], fam_ids("W2"))
    vrow("H-OPTW2-P1", ["P1"])
    vrow("H-OPTW2-P2", ["P2a", "P2b"])
    # ---------------- M
    add("H-OPTW2-M1", "inconclusive", {}, {h: x.get("all") for h, x in MK["horizons"].items()},
        {"buckets_1h": {k: v for k, v in MK["horizons"]["1h"].items() if "|" in k}, "fee_check": MK.get("fee_check"), "descriptive": True,
         "window": [MK["first"], MK["last"]]}, "bp of the underlying per print, day-clustered; all days clean_holdout")
    # ---------------- BK
    def bkm(sid, s):
        x = B.get(sid, {})
        return {"wf": x.get(f"wf_{s}"), "static": x.get(f"static_{s}"), "v1b_sharpe": x.get(f"v1b_sharpe_{s}"), "wf_on_share": x.get(f"wf_on_share_{s}"),
                "corr": x.get(f"corr_{s}")}
    g1 = "G1|strangle25|BAND10-MCHASE"
    if g1 in B:
        add("H-OPTW2-BK1", B[g1]["verdict"], bkm(g1, "IS"), bkm(g1, "HO"),
            {k: B[g1].get(k) for k in ("corr_pearson", "corr_spearman", "corr_v1b_drawdown_days", "corr_lower_tail", "coexceed", "gates")},
            "daily; Delta Sharpe of v1b + (1/3) z vs v1b, paired stationary bootstrap (block 10)")
    others = {k: v for k, v in B.items() if k != g1}
    rank = sorted(others, key=lambda k: -(others[k].get("wf_IS", {}).get("delta") or -9))
    add("H-OPTW2-BK2", "supports" if any(others[k]["verdict"] == "supports" for k in others) else "inconclusive",
        {k: bkm(k, "IS") for k in rank}, {k: bkm(k, "HO") for k in rank},
        {"rank_by_wf_IS_delta": rank, "per_stream_verdict": {k: others[k]["verdict"] for k in rank},
         "corr": {k: {c: others[k].get(c) for c in ("corr_pearson", "corr_v1b_drawdown_days", "corr_lower_tail", "coexceed")} for k in rank}},
        "daily; Delta Sharpe of v1b + (1/3) z vs v1b")
    with (OUT / "result_rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")
    print(len(rows), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
