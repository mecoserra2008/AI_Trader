"""EXECV1C result rows (append-only, research/hypotheses_results.jsonl via ai_trader.research.hypotheses.record).

Every row carries a top-level `tier3a` boolean (META2 rule 3). Verdicts follow the registered success rules; both segment
rows carry the overall verdict, with the per-segment reading in the metrics (the CASCLONG convention).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.execv1c.record
"""

from __future__ import annotations

import json

from ai_trader.research.execv1c import common as C

DATA = "data/research/execv1c (measure.json, book.json, books.parquet, coin/*)"
NOTE = "EXECV1C (registered 4eef4d9); report research/reports/execv1c_2026-12-27.md"


def _r(x, nd: int = 5):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, nd) for v in x]
    return x


def seg_v(mean, p, alpha=0.05):
    if mean is None:
        return "inconclusive"
    return "supports" if (mean > 0 and p is not None and p < alpha) else ("contradicts" if mean <= 0 else "inconclusive")


def rows() -> list[tuple[str, str, str, dict, str]]:
    m = json.loads((C.OUT / "measure.json").read_text(encoding="utf-8"))
    b = json.loads((C.OUT / "book.json").read_text(encoding="utf-8"))
    out = []
    # ---------------- H-EXECV1C-1
    is_, ho = m["h1"]["E|T15|IS"], m["h1"]["E|T15|HO"]
    s_is, s_ho = seg_v(is_["mean"], is_["p_one"]), seg_v(ho["mean"], ho["p_one"])
    overall = "supports" if (s_is == "supports" and s_ho == "supports") else ("contradicts" if is_["mean"] <= 0 else "inconclusive")
    info = {k: {kk: m["h1"][k][kk] for kk in ("n", "mean", "t", "p_one", "fill_rate", "miss_n", "miss_drift_bp_mean")} for k in m["h1"] if not k.startswith("E|T15")}
    for seg, x, sv in (("llm_in_sample", is_, s_is), ("clean_holdout", ho, s_ho)):
        out.append(("H-EXECV1C-1", seg, overall, {"tier3a": False, "segment_reading": sv, "overall": overall, "units": "R per entry decision (official den)",
                                                  **{k: x[k] for k in ("n", "clusters", "mean", "se", "t", "p_one", "ci90", "fill_rate", "save_R_mean", "miss_n",
                                                                       "miss_drift_bp_mean", "miss_drift_bp_median", "miss_g_mean_R")},
                                                  "measured_spread": x["measured_spread"], "info_other_T_and_exits": info},
                    "CHASE_15 entry-leg gain vs taker; F5 1 bp trade-through within 15 min"))
    # ---------------- H-EXECV1C-2
    a, h = m["h2_markouts"]["H2|T15|IS"], m["h2_markouts"]["H2|T15|HO"]
    s_is = "supports" if (a["diff"] > 0 and a.get("p_one", 1) < 0.05) else ("contradicts" if a["diff"] <= 0 else "inconclusive")
    s_ho = "supports" if (h["diff"] > 0 and (h.get("p_one") or 1) < 0.05) else ("contradicts" if h["diff"] <= 0 else "inconclusive")
    overall2 = "supports" if (s_is == "supports" and s_ho == "supports") else ("contradicts" if a["diff"] <= 0 else "inconclusive")
    for seg, x, sv in (("llm_in_sample", a, s_is), ("clean_holdout", h, s_ho)):
        out.append(("H-EXECV1C-2", seg, overall2, {"tier3a": False, "segment_reading": sv, "overall": overall2, "units": "official net R per trade, missed - filled", **x,
                                                   "T5": m["h2_markouts"][f"H2|T5|{'IS' if seg == 'llm_in_sample' else 'HO'}"],
                                                   "T60": m["h2_markouts"][f"H2|T60|{'IS' if seg == 'llm_in_sample' else 'HO'}"]},
                    "null polarity: the missed entries are NOT the runners in-sample"))
    # ---------------- descriptive Stage 1
    fp = m["fill"]["pooled"]
    out.append(("D-EXECV1C-FILL", "pooled", "inconclusive", {"tier3a": False, "descriptive": True, "n_decisions": m["n_decisions"],
                                                             "F5_E_IS": {k: fp["E|IS"][k]["rate"] for k in fp["E|IS"] if k.startswith("T") and "touch" not in k},
                                                             "F5_E_HO": {k: fp["E|HO"][k]["rate"] for k in fp["E|HO"] if k.startswith("T") and "touch" not in k},
                                                             "F5_X_IS": {k: fp["X|IS"][k]["rate"] for k in fp["X|IS"] if k.startswith("T") and "touch" not in k},
                                                             "F5_A_IS": {k: fp["A|IS"][k]["rate"] for k in fp["A|IS"] if k.startswith("T") and "touch" not in k},
                                                             "F5_A_HO": {k: fp["A|HO"][k]["rate"] for k in fp["A|HO"] if k.startswith("T") and "touch" not in k},
                                                             "F5_touch_rule_note": "the touch rule fills ~100 % by construction (the close itself trades in the next 5m bar); not informative",
                                                             "by_year_E_T15": {k: v["rate"] for k, v in m["fill"]["by_year_E_T15"].items()},
                                                             "per_coin_E_T15": {k: v["T15"]["rate"] for k, v in m["fill"]["per_coin_E"].items()},
                                                             "F3_A": {k: (v["rate"] if isinstance(v, dict) and "rate" in v else v) for k, v in m["f3"]["A"].items()},
                                                             "F3_covered_E_X": [m["f3"]["E"]["n"], m["f3"]["X"]["n"]], "m5_info": m["m5_info"]},
                "fill table; F3 = flow_3s holdout only"))
    mk = {k: {"missed": v["missed"].get("mean"), "filled": v["filled"].get("mean"), "diff": v["diff"].get("diff"), "p_one": v["diff"].get("p_one")}
          for k, v in m["h2_markouts"].items() if k.startswith("M|") and "|T15|" in k}
    out.append(("D-EXECV1C-M", "pooled", "inconclusive", {"tier3a": False, "descriptive": True, "units": "sigma4h, order direction", "markouts_T15": mk},
                "markouts filled vs missed"))
    out.append(("D-EXECV1C-C", "pooled", "inconclusive", {"tier3a": False, "descriptive": True, "cost": m["cost"], "half_spread_bp": m["half_spread_bp"],
                                                          "F3_A_touch_cost_bp": m["f3"]["A"]["touch_cost_bp"]},
                "saving net of misses; break-even missed-fill rates"))
    out.append(("D-EXECV1C-P", "pooled", "inconclusive", {"tier3a": False, "descriptive": True, **m["paper"]}, "paper peg checks vs the fill model"))
    # ---------------- H-EXECV1C-B
    B = b["B"]
    for seg, sk in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        c = B["compare"][sk]["WF|TAKER"]
        out.append(("H-EXECV1C-B", seg, B["verdict"]["verdict"], {
            "tier3a": B["verdict"]["verdict"] == "supports", "segment_reading": B["verdict"]["llm_in_sample" if sk == "IS" else "clean_holdout"],
            "wf_choice": b["wf_choice"], "alt_sharpe": c["alt"]["sharpe"], "base_sharpe": c["base"]["sharpe"], "diff": c["diff"]["diff"], "p_le0": c["diff"]["p_le0"],
            "p_ge0": c["diff"]["p_ge0"], "ci90": c["diff"]["ci90"], "es5_alt": c["alt"]["es5"], "es5_base": c["base"]["es5"], "es5_diff": c["es5_diff"]["diff"],
            "dd_diff": c["dd_diff"]["diff"], "nw_t_diff": c["nw_t_diff"], "mde_sharpe": B["mde_sharpe"][sk], "vs_official": B["compare"][sk]["WF|OFFICIAL"]["diff"],
            "dsr_WF_IS": b["dsr_WF_IS"] if sk == "IS" else None, "segment": f"2026-07-01..{C.END_DAY}" if sk == "HO" else "2023-01-01..2026-06-30"},
            "v1c with walk-forward-chosen execution vs v1c with taker execution (section 3a)"))
    K = {seg: {k: {"alt": v["alt"]["sharpe"], "base": v["base"]["sharpe"], "diff": v["diff"]["diff"], "p_le0": v["diff"]["p_le0"], "p_ge0": v["diff"]["p_ge0"],
                   "es5_alt": v["alt"]["es5"], "es5_diff": v["es5_diff"]["diff"], "maxdd_alt": v["alt"]["max_dd"]} for k, v in b["K"][seg].items()} for seg in b["K"]}
    X = {seg: {k: {"diff": v["diff"]["diff"], "p_le0": v["diff"]["p_le0"], "ci90": v["diff"]["ci90"]} for k, v in b["exploratory_post_hoc"]["K"][seg].items()}
         for seg in b["exploratory_post_hoc"]["K"]}
    out.append(("D-EXECV1C-K", "pooled", "inconclusive", {"tier3a": False, "descriptive": True, "books": K, "trades": b["trades"],
                                                          "exploratory_post_hoc_maker_entry_taker_exit": X, "repro": b["repro"]},
                "v1c by policy; exploratory post hoc rows labelled"))
    # ---------------- D-EXECV1C-R
    bh_is = {"H-EXECV1C-1": m["h1"]["E|T15|IS"]["p_one"], "H-EXECV1C-2": m["h2_markouts"]["H2|T15|IS"].get("p_one"), "H-EXECV1C-B": B["compare"]["IS"]["WF|TAKER"]["diff"]["p_le0"]}
    srt = sorted(bh_is.items(), key=lambda kv: kv[1])
    k_pass = max([i + 1 for i, (_, p) in enumerate(srt) if p <= 0.10 * (i + 1) / len(srt)] or [0])
    bh = {k: i < k_pass for i, (k, _) in enumerate(srt)}
    out.append(("D-EXECV1C-R", "pooled", "inconclusive", {
        "tier3a": False, "descriptive": True, "H1": overall, "H2": overall2, "B": B["verdict"]["verdict"], "bh_q10_IS": bh,
        "rule_a": "met: H-EXECV1C-1 IS holds (p 0.03) with a positive HO; SKIP does not beat CHASE out of sample (the walk-forward SKIP book lost to TAKER in both segments; SKIP_5 / SKIP_15 lose in HO) -> recommend maker-first entries with a taker chase, never maker-or-skip; H-EXECV1C-B did not support, so no T is named by the rule (T 15, the paper's window, is inside the measured break-even)",
        "rule_b": "not met: CHASE_15 minus OFFICIAL v1c Sharpe -0.014 IS (threshold -0.05) -> no re-costing of the v1c reference",
        "rule_c": "not met: miss rate (5.2 % IS at T 15, break-even 8.7 %) and miss drift are determined at the size that decides (a); the paper PegChecker already logs the 15-min fills -> no new shadow-fill block",
        "rule_d": "nothing changed in live / paper execution, configs, risk engine, loops or Book v1c", "forward_read": False}, "decision rule outcome"))
    return out


def run() -> list[dict]:
    from ai_trader.research import hypotheses as Hy

    res = []
    for hid, seg, verdict, metrics, note in rows():
        res.append(Hy.record(hid, seg, verdict, _r(metrics), note=f"{NOTE}; {note}", data=DATA))
    return res


if __name__ == "__main__":
    for r in rows():
        print(r[0], r[1], r[2], r[3].get("tier3a"))
