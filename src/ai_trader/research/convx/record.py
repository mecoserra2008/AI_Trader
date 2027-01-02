"""CONVX bookkeeping: result rows via hypotheses.record (captured LF appends under data/research/convx/append/) and one diary entry.
Not frozen (written after the run).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.convx.record <premise> <registered> <ledger>
"""

from __future__ import annotations

import sys

from ai_trader.research import ledger as LG

from . import common as C

DATA = "data/research/convx/res.json, premise.json, weeks.npz (betatr/series.npz sha 61d5d2c7d9734951; Deribit BTC month files, read only)"


def sidak(p: float, n: int) -> float:
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** n)


def main(premise: str, registered: str, ledger: str, body_extra: str = "") -> None:
    pr, rs = C.load("premise.json"), C.load("res.json")
    nT = LG.n_trials("TREND")
    common = {"premise_commit": premise, "registered_commit": registered, "ledger_commit": ledger, "run_code": f"convx.run frozen at {premise}"}
    cells, v = rs["cells"], rs["verdict"]
    arms = {k: {c: {kk: r[kk] for kk in ("n", "delta", "be_t", "be_s", "hi", "lo")} for c, r in a.items()} for k, a in rs["arms"].items()}
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        c = cells[key]
        m = {"delta": c["delta"], "be_trend": c["be_t"], "be_straddle": c["be_s"], "hi": c["hi"], "lo": c["lo"], "families": c["fam"],
             "trend_fit": c["trend"], "straddle_fit": c["straddle"], "n_weeks": c["n"], "n_trials_TREND": nT,
             "kind": "mechanical (measurement)", "tier3a": False, "power_x05_premise": pr["power"]["IS_at_0.3_x05" if key == "IS" else "HO_at_0.3_x05"]} | common
        if key == "IS":
            m |= {"eras": {e: {kk: cells[e][kk] for kk in ("n", "delta", "be_t", "be_s", "hi", "lo")} for e in C.IS_ERAS},
                  "n_eras_above": v["n_eras_above"], "arms": arms, "notional": rs["notional"]}
        C.record("MEC-CONVX-COST", seg, v[seg], m, f"mechanical verdict per registration {registered} (widest of four centred families; 2-of-3 era clause)", data=DATA)
    C.record("MEC-CONVX-COST", "pooled", v["llm_in_sample"] if v["llm_in_sample"] == v["clean_holdout"] else "inconclusive",
             {"llm_in_sample": v["llm_in_sample"], "clean_holdout": v["clean_holdout"], "tier3a": False} | common, "pooled per protocol", data=DATA)
    C.record("D-CONVX-P", "llm_in_sample", "inconclusive",
             {"checks": pr["checks"], "all_pass": pr["all_pass"], "rb1": pr["rb1"], "counts": pr["counts"], "power": pr["power"],
              "later_proxy": pr.get("later_proxy"), "descriptive": True, "tier3a": False} | common,
             "CONVX premise: RB-1 exact; counts; calibrated lines; IP-1 proxy", data=DATA)
    e = {k: cells[k] for k in ("E1", "E2", "E3")}
    body = (
        f"CONVX (IDEATION-26 programme 4) priced spec A's BTC convexity against Deribit's 7-day ATM straddle. Premise {premise} "
        f"(committed alone), registration {registered}, ledger {ledger}; run code frozen at {premise}.\n\n"
        f"MEC-CONVX-COST IS: break-even weekly move (weekly house-sigma units) trend {cells['IS']['be_t']:.2f} vs straddle "
        f"{cells['IS']['be_s']:.2f}, Delta {cells['IS']['delta']:+.3f} above the pooled line {cells['IS']['hi']:+.3f}, but no era clears "
        f"its own line (E1 {e['E1']['delta']:+.2f} vs {e['E1']['hi']:.2f}, E2 {e['E2']['delta']:+.2f} vs {e['E2']['hi']:.2f}, E3 "
        f"{e['E3']['delta']:+.2f} vs {e['E3']['hi']:.2f}): INCONCLUSIVE by the 2-of-3 clause (convexity precondition passed, b_t "
        f"{cells['IS']['b_t']:.3f} vs {cells['IS']['b_line']:.3f}). HO: Delta {cells['HO']['delta']:+.2f} vs {cells['HO']['hi']:.2f} on "
        f"{cells['HO']['n']} weeks: inconclusive. Every era and HO point the same way (trend cheaper) and every arm's IS Delta is "
        "positive (0.15-0.73); the long-trade leg alone clears its line, the short-trade leg does not.\n\n"
        "Reading: the point estimates say trend needs roughly a 0.9-sigma week to pay for itself against about 1.3 sigma for the "
        "straddle, but the registered rule cannot separate that from noise era by era (its power at a true 0.5-sigma gap was 0.12 "
        "after the haircut). No tier 3a (measurement). Pair (OVL-CONVX-PAIR) still waits for D-TCAL-3 and must disclose this result "
        "as seen. Later read MEC-CONVX-COST-L 2028-01-10 (data-failed unless the user refreshes the 2027 BTC option month files). "
        "Report research/reports/convx_2027-01-02.md; nothing applied.\n\n"
        "Mistakes: one command containing a bare ungoverned python call (-c 1) was issued while drafting a file and was denied by the "
        "harness (it did not run); the first null run showed the ideation's widest-over-all-families rule could never contradict "
        "(shift and random-entry worlds cap BE); fixed before registration and disclosed. The premise waited about an hour for RAM "
        "admission. " + body_extra)
    C.diary("result", "CONVX: trend's convexity looks cheaper than the weekly straddle, but no era clears its line", body,
            hyps=["MEC-CONVX-COST", "D-CONVX-P", "MEC-CONVX-COST-L"])
    return None


if __name__ == "__main__":
    main(*sys.argv[1:4])
