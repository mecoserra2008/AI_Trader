"""TRCROWD bookkeeping (added after the run; not frozen): result rows via hypotheses.record (captured appends) and the programme's
diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trcrowd.record rows diary
"""

from __future__ import annotations

import json
import sys

from . import common as C

DIARY_PATH = C.OUT / "diary_entries.json"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    r, a, pr = C.load("res_main.json"), C.load("res_arms.json"), C.load("premise.json")
    D, L, P = r["D"], r["lines"], r["p"]
    nf = r["n_trials"]["family"]
    p = P["POOL"]["lower"]
    pw = pr["nulls"]["power"]
    arms = {k: ({"POOL": v["POOL"], "P3": v.get("P3"), "lines_POOL": v["lines_POOL"]} if isinstance(v, dict) and "lines_POOL" in v else v)
            for k, v in a.items() if k != "elapsed_s"}
    base = {"D": {c: D[c]["D"] for c in D}, "b_c": {c: D[c]["b_c"] for c in D}, "b_u": {c: D[c]["b_u"] for c in D},
            "n_crowded": {c: D[c]["n_c"] for c in D}, "n_uncrowded": {c: D[c]["n_u"] for c in D},
            "lines": {c: [L[c]["lo"], L[c]["hi"]] for c in L}, "p": P, "decisive_p": p, "holm": p,
            "sidak_family": sidak(p, nf), "n_family": nf, "ledger_family": r["ledger_family"], "registry_family": C.FAM_M,
            "prior": C.PRIOR["MEC-FUT-TSCROWD"], "diag_t": r["diag"], "interaction_arm": r["interaction_arm"],
            "power_rule_x05": {g: v["rule_support_haircut"] for g, v in pw.items()},
            "premise_fixes": ["contradiction line widest q975 (planted LFO false contradiction 6.9 % with q95)",
                              "2027 read in the interaction form at q025 (split form undefined in one year; q05 false support 8.4 %)"],
            "tier3a": False, "post_hoc": False}
    out = []
    note = (f"TRCROWD MEC-FUT-TSCROWD llm_in_sample: D = b_crowded - b_uncrowded pooled 2007-26H1 {D['POOL']['D']:+.4f} "
            f"(b_c {D['POOL']['b_c']:+.4f}, b_u {D['POOL']['b_u']:+.4f}; lines {L['POOL']['lo']:+.4f} / {L['POOL']['hi']:+.4f}; lower p {p:.2f}); "
            f"P3 {D['P3']['D']:+.4f} (b_c {D['P3']['b_c']:+.4f}, b_u {D['P3']['b_u']:+.4f}: both reversed); E07 / P1 / P2 "
            f"{D['E07']['D']:+.4f} / {D['P1']['D']:+.4f} / {D['P2']['D']:+.4f}; D_cond {a['D_cond']['POOL']['D_cond']:+.4f} (lines "
            f"{a['D_cond']['lines_POOL'][0]:+.4f} / {a['D_cond']['lines_POOL'][1]:+.4f}); every arm inside its lines; power x0.5 0.16 at -0.03")
    out.append(C.record("MEC-FUT-TSCROWD", "llm_in_sample", r["verdicts"]["llm_in_sample"], dict(base, arms=arms), note,
                        data="data/research/trcrowd/res_main.json"))
    out.append(C.record("MEC-FUT-TSCROWD", "clean_holdout", r["verdicts"]["clean_holdout"],
                        dict(base, HO_split="undefined (no market has crowded HO rows of both signs)", HO_int=r["interaction_arm"]["HO"]),
                        f"TRCROWD MEC-FUT-TSCROWD clean_holdout (26 weeks): split-form D undefined (premise: 0 of 14 markets with crowded HO rows "
                        f"carry both signs), inconclusive by construction; interaction arm D_int {r['interaction_arm']['HO']['D_int']:+.3f} vs lines "
                        f"{r['interaction_arm']['HO']['lo']:+.3f} / {r['interaction_arm']['HO']['hi']:+.3f}; later read MEC-FUT-TSCROWD-L "
                        "(data-failed unless refreshed (user))", data="data/research/trcrowd/res_main.json"))
    b = pr["build"]
    out.append(C.record("D-TRCROWD-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "units": b["units"],
                         "releases": b["releases"], "counts": b["counts"], "by_class_POOL": b["by_class_POOL"], "confound": b["confound"],
                         "identification": pr["nulls"]["identification"], "calib": pr["nulls"]["calib"], "calib_before_fix": pr["nulls"]["fix"]["before"]["calib"],
                         "naive_rule_false_support": pr["nulls"]["naive_rule_false_support"], "power": pw,
                         "interaction_calib": {k: {c: v[c]["max_false_support"] for c in v} for k, v in pr["intfix"].items() if k.startswith("q_lo")},
                         "tier3a": False},
                        "TRCROWD premise descriptive (placeholder verdict); RB-1 exact (15 / 15); two fixes and one identification finding disclosed",
                        data="data/research/trcrowd/premise.json"))
    out.append(C.record("D-P3REV-DECOMP", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "post_hoc": True, "part1": b["p3rev_decomp"], "part2": r["p3rev_split"], "tier3a": False},
                        f"TRCROWD D-P3REV-DECOMP (post hoc): FUTHZ's P3 b26 -0.0717 carried by COT markets -0.050 and others -0.022 (FX, rates, "
                        f"energy broadest); within P3 mean x*y crowded {r['p3rev_split']['P3']['mean_xy_crowded']:+.4f} vs uncrowded "
                        f"{r['p3rev_split']['P3']['mean_xy_uncrowded']:+.4f}; crowded rows hold {100 * r['p3rev_split']['P3']['share_rows_crowded']:.1f} % "
                        f"of rows and {100 * r['p3rev_split']['P3']['share_sum_xy_from_crowded']:.1f} % of the summed x*y: the reversal is not a crowding effect",
                        data="data/research/trcrowd/res_main.json"))
    f = pr["feed"]
    out.append(C.record("D-COTR5S-FEED", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "rb1_cotr5s": f["rb1_cotr5s"], "forward": f["forward"], "cftc": f["cftc"], "power_fwd": f["power_fwd"],
                         "feasibility": pr["feasibility_fwd"], "tier3a": False},
                        "TRCROWD D-COTR5S-FEED: slim path exact (2e-17; 590 MB peak); no passive CFTC path, user-run refresh path exists; "
                        "FWD-COTR5S-F registered as data-failed unless refreshed (user)", data="data/research/trcrowd/premise_feed.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


def diary() -> None:
    for e in json.loads(DIARY_PATH.read_text(encoding="utf-8")):
        C.diary(e["kind"], e["title"], e["body"], hyps=tuple(e.get("hyps", ("MEC-FUT-TSCROWD", "FWD-COTR5S-F"))))
    C.log("[diary] done")


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
