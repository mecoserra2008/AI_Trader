"""UNTESTED-2: build and append the result rows of batches 1 and 2 (one call; refuses to run twice).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.record [--dry]
"""

from __future__ import annotations

import sys

from ai_trader.research import hypotheses, ledger
from ai_trader.research.untested2.common import holm, load_json, sidak

AS_OF_D = "2026-12-29"
REG = {"b1": "821f7e9", "b2": "f10b33d"}
FAMILY = {"H-FPT-8": "FORECAST", "H-FPT-10": "FORECAST", "H-AS1": "MM", "H-RV4": "RV", "H-F5": "TREND_OVERLAY",
          "D-UNT2-0": "OTHER", "D-UNT2-1": "OTHER"}
META2 = {"H-FPT-8": 0.047, "H-FPT-10": 0.047, "H-AS1": 0.087, "H-RV4": "<= 0.200", "H-F5": 0.108}
D = "data/research/untested2/"


def common(hid: str, batch: str, decisive: dict, h: dict) -> dict:
    fam = FAMILY[hid]
    n_f = ledger.n_trials(fam, AS_OF_D)
    n_p = ledger.n_trials("PROGRAM", AS_OF_D)
    p = decisive.get(hid)
    return {"programme": "UNTESTED-2", "batch": batch, "registration": REG[batch], "ledger_family": fam, "meta2_prior": META2.get(hid),
            "decisive_p": p, "batch_holm_p": h.get(hid), "sidak_family": {"N": n_f, "p": sidak(p, n_f)},
            "sidak_program": {"N": n_p, "p": sidak(p, n_p)}}


def lord(ps: list[float]) -> dict:
    from ai_trader.research.untested2.fpt8 import lord_alpha

    return lord_alpha(ps)


def build() -> list[tuple]:
    rows = []
    # ------------------------------------------------------------------ batch 1
    d0p, d0g, rep = load_json("d0_pit.json"), load_json("d0_glmh.json"), load_json("ws01_11_repro.json")
    a8, b8 = load_json("fpt8_stageA.json"), load_json("fpt8_stageB.json")
    a10, b10 = load_json("fpt10_stageA.json"), load_json("fpt10_stageB.json")
    dec1 = {"H-FPT-8": a8["main"]["p_gt"], "H-FPT-10": a10["stage_a_p"]}
    h1 = holm(dec1)
    lp = lord([b8["main"]["p_gt"], b10["confirm_p"]])
    rows.append(("D-UNT2-0", "pooled", "inconclusive", {
        "descriptive": True, "pit_pass": d0p["pass"], "pit": {k: {"n": d0p[k]["n"], "n_ok": d0p[k]["n_ok"]} for k in ("labels", "cells", "levels", "stress_entries")},
        "counts": d0p["counts"], "glmh_fold0": d0g,
        "stress_ws01_repro": {**rep, "explained": "n 618 exact; WS01's -0.027 is the closed-trade mean WITHOUT funding (-0.0269); with funding (D7b) "
                                                  "-0.0283; the fresh run at the stress design as_of equals the stored trades exactly"},
        **common("D-UNT2-0", "b1", {}, {})},
        "PIT spot checks exact (70 values: FPT labels, R9 cell codes, level prices, stress entries); GLM-H fold-0 refit reproduces the "
        "cached OOF probabilities to float16 resolution; the WS01 shock_regime holdout reproduces (funding explains the 0.0013 R gap).",
        D + "d0_pit.json, d0_glmh.json, ws01_11_repro.json"))
    # H-FPT-8
    v8a = a8["verdict"]
    m8b = b8["main"]
    fam8b = min(1.0, 2 * m8b["p_gt"])
    if lp["reject"][0] and fam8b < 0.05 and a8["main"]["mean"] > 0:
        v8b = "supports"
    elif m8b["mean"] < 0 and min(1.0, 2 * m8b["p_lt"]) < 0.05:
        v8b = "contradicts"
    else:
        v8b = "inconclusive"
    ov8 = "supports" if v8b == "supports" else ("contradicts" if v8b == "contradicts" or v8a == "contradicts" else "inconclusive")
    caveat8 = ("The registered statistic weights each UTC day equally. The POOLED up-first share among R9 exits is 0.402 in-sample and 0.408 "
               "in the holdout (down first dominates); the daily mean is positive because days with few R9 rows rebound while crash "
               "days with many R9 rows keep falling. Do not read the in-sample 'supports' as 'R9 rebounds'.")
    rows.append(("H-FPT-8", "llm_in_sample", v8a, {"verdict_overall": ov8, "stage": "A", **a8["main"], "family_holm_p": a8["family_holm_p"],
                 "ohlc_sensitivity": a8["ohlc_sensitivity"], "codes": a8["codes"], "window": [a8["first"], a8["last"]],
                 "deflation": "not applied (no grid, no selection; D2)", "caveat": caveat8, **common("H-FPT-8", "b1", dec1, h1)},
                 "FPT hourly labels, origins in v0 cell R9 (bar t-1), symmetric pairs k 1/1.5/2 x h 4/24; daily (up-down)/exits, NW lag 5.",
                 D + "fpt8_stageA.json"))
    rows.append(("H-FPT-8", "clean_holdout", v8b, {"verdict_overall": ov8, "stage": "B", "read": True, **m8b, "family_holm_confirm_p": fam8b,
                 "lord_pp": {"alpha_t": lp["alpha_t"][0], "reject": lp["reject"][0], "n_prior_tests": lp["n_prior_tests"],
                             "replay_matches_file": lp["replay_matches_file"], "written_to_stream": False},
                 "ohlc_sensitivity": b8["ohlc_sensitivity"], "window": [b8["first"], b8["last"]], "caveat": caveat8,
                 **common("H-FPT-8", "b1", dec1, h1)},
                 "Read once after the stage-A pass (logged in data/research/untested2/holdout_access.jsonl); LORD++ replayed in memory.",
                 D + "fpt8_stageB.json"))
    # H-FPT-10
    v10a = a10["verdict"]
    passed = {g for g, v in a10["groups"].items() if v["holm_p"] < 0.05}
    same = [g for g in passed if (b10["groups"][g]["beta"] > 0) == (a10["groups"][g]["beta"] > 0)]
    both = [g for g in same if b10["groups"][g]["holm_p"] < 0.05]
    if both and lp["reject"][1] and b10["family_holm_confirm_p"] < 0.05:
        v10b = "supports"
    else:
        v10b = "inconclusive"
    ov10 = "supports" if v10b == "supports" else "inconclusive"
    caveat10 = ("No intercept: each group coefficient also absorbs any general GLM-H miscalibration at these distances. The round-number "
                "group (beta near 0 in-sample) acts as the internal reference; pivots and prior-day levels are touched about 1 pp less "
                "often than distance alone predicts in-sample (e.g. 1h pivots within 4 h: 21.7 % vs 23.2 %).")
    rows.append(("H-FPT-10", "llm_in_sample", v10a, {"verdict_overall": ov10, "stage": "A", "groups": a10["groups"], "stage_a_p": a10["stage_a_p"],
                 "family_holm_p": a10["family_holm_p"], "n_level_rows": a10["n_level_rows"],
                 "folds": [{k: f[k] for k in ("fold", "n", "n_days", "beta", "var", "touch_rate", "offset_rate", "nu", "epochs")} for f in a10["folds"]],
                 "by_group_h_fold0": a10["folds"][0]["by_group_h"], "deflation": "not applied (no grid, no selection; D2)", "caveat": caveat10,
                 **common("H-FPT-10", "b1", dec1, h1)},
                 "Logistic of level touch (4 h and 24 h pooled) on four group dummies, offset logit GLM-H at the level's distance; fold-averaged "
                 "coefficients and day-clustered NW-5 variances; Holm over four, family Holm x2 (H-FPT-9 not run).", D + "fpt10_stageA.json"))
    rows.append(("H-FPT-10", "clean_holdout", v10b, {"verdict_overall": ov10, "stage": "B", "read": True, "groups": b10["groups"],
                 "confirm_p": b10["confirm_p"], "family_holm_confirm_p": b10["family_holm_confirm_p"], "passed_in_sample": sorted(passed),
                 "same_sign_in_holdout": sorted(same), "n": b10["n"], "n_days": b10["n_days"], "touch_rate": b10["touch_rate"],
                 "offset_rate": b10["offset_rate"], "by_group_h": b10["by_group_h"],
                 "lord_pp": {"alpha_t": lp["alpha_t"][1], "reject": lp["reject"][1], "written_to_stream": False},
                 "glmh_stageB": {"nu": b10["nu"], "epochs": b10["epochs"]}, "caveat": caveat10, **common("H-FPT-10", "b1", dec1, h1)},
                 "Read once after the stage-A pass: holdout levels built with fpt.levels.symbol_levels (bars < 2026-12-06), frozen stage-B GLM-H.",
                 D + "fpt10_stageB.json, levels_ho/"))
    # ------------------------------------------------------------------ batch 2
    try:
        d1, as1, rv4, f5 = (load_json(x) for x in ("d1_flow.json", "as1_results.json", "rv4_results.json", "f5_results.json"))
    except FileNotFoundError:
        return rows
    dec2 = {"H-AS1": as1["decisive_p"], "H-RV4": rv4["decisive_p"], "H-F5": f5["decisive_p"]}
    h2 = holm(dec2)
    rows.append(("D-UNT2-1", "pooled", "inconclusive", {"descriptive": True, "pass": d1["pass"],
                 "values": {"n": len(d1["values"]), "n_ok": sum(x["ok"] for x in d1["values"])},
                 "rollup": {"n": len(d1["rollup"]), "n_ok": sum(x["ok"] for x in d1["rollup"])}, "ticks": d1["ticks"],
                 **common("D-UNT2-1", "b2", {}, {})},
                 "flow_3s day files vs direct Lake.read_asof; 3 s -> 1 minute sums vs the lake's flow_1m.", D + "d1_flow.json"))
    rows.append(("H-AS1", "clean_holdout", as1["verdict"], {"verdict_overall": as1["verdict"], "split": "Part A 2026-11-07..12-02 / Part B 12-03..12-28",
                 "A": {k: v for k, v in as1["A"].items() if k != "per_perp"}, "B": {k: v for k, v in as1["B"].items() if k != "per_perp"},
                 "all": {k: v for k, v in as1["all"].items() if k != "per_perp"}, "profile_bp": as1["profile_bp"], "ratio_300_60": as1["ratio_300_60"],
                 "peak_h": as1["peak_h"], "per_perp_A": as1["A"]["per_perp"], **common("H-AS1", "b2", dec2, h2)},
                 "flow_3s, 20 Tier-A perps; |OFI z| >= 2 vs trailing hour; signed mid markouts 3/30/60/300 s; hourly clusters, pooled NW lag 2.",
                 D + "as1_results.json"))
    rows.append(("H-RV4", "clean_holdout", rv4["verdict"], {"verdict_overall": rv4["verdict"], "split": "Part A 2026-11-07..12-02 / Part B 12-03..12-28",
                 "A": rv4["A"], "B": rv4["B"], "all": {k: v for k, v in rv4["all"].items() if k != "per_pair"}, "n_events": rv4["n_events"],
                 "sample_condition": ">= 14 days of collection: 52 days", **common("H-RV4", "b2", dec2, h2)},
                 "flow_3s, 20 Tier-A spot/perp pairs; basis |z| >= 3 vs trailing day, declustered 60 min; reversion fraction at 60 min.",
                 D + "rv4_results.json, rv4_events.parquet"))
    rows.append(("H-F5", "clean_holdout", f5["verdict"], {"verdict_overall": f5["verdict"], "split": "Part A 2026-11-07..12-02 / Part B 12-03..12-28",
                 "A": f5["A"], "B": f5["B"], "all": f5["all"], "n_decisions": f5["n_decisions"], "n_ok": f5["n_ok"],
                 "power_note": "about 50 decisions per part", **common("H-F5", "b2", dec2, h2)},
                 "101 frozen 4h-unit entries on 13 Tier-A perps; immediate vs OBI-timed (side x obi_l1 >= 0.2) re-pegged touch limit, 15-min "
                 "window, chase at the far touch; execv1c fill model; sign test.", D + "f5_results.json, f5_sim.parquet"))
    return rows


def main() -> None:
    rows = build()
    done = {(r["id"], r["segment"]) for r in hypotheses.results() if r.get("metrics", {}).get("programme") == "UNTESTED-2"}
    todo = [r for r in rows if (r[0], r[1]) not in done]
    for hid, seg, v, m, note, data in todo:
        print(hid, seg, v, "holm", m.get("batch_holm_p"), "p", m.get("decisive_p"))
        if "--dry" not in sys.argv:
            hypotheses.record(hid, seg, v, m, note=note, data=data)
    print(len(todo), "rows", "(dry)" if "--dry" in sys.argv else "")


if __name__ == "__main__":
    main()
