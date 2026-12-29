"""LIQCOST verdicts and result rows (research/hypotheses_pending/LIQCOST.yaml).

Rules (registered):
- MEC-LQ-STOPSLIP (primary; the verdict uses the mid tier): a part passes iff its gate holds (>= 200 inside events on >= 5
  days), the day-bootstrap lb95 of R = p99(S | inside) / p99(S | outside) > 1, R >= 1.5, AND the mid tier's decisive p is
  below 0.05 after Holm over the two tiers (mid, illiquid); a part fails iff ub95 < 1.25. The illiquid tier is reported by
  the same rule (an arm, not a verdict).
- Secondaries MEC-LQ-PEGCOST and MEC-LQPX: Holm over their two decisive p; a secondary supports only if it passes AND its
  Holm-adjusted p < 0.05. PEGCOST: a part passes iff lb95 of the tier-matched difference > 0 and the difference >= 2 bp;
  fails iff ub95 < 2 bp. LQPX: a part passes iff ub95 of the median long offset < -20 bp AND lb95 of the median short
  offset > +20 bp; fails iff lb95(long) > -20 or ub95(short) < +20.
- Decisive p = the larger of the two parts' bootstrap p (floor 1 / 2001). Two-part ids: Part A supports iff it passes,
  contradicts iff it fails; Part B supports iff A supports and B passes, contradicts iff B fails; overall supports iff both
  support, contradicts iff either contradicts, else inconclusive.
- Harsh readings: Sidak at ledger.n_trials('FORECAST') and ('PROGRAM') from origin's ledger (LIQCOST_LEDGER_ROOT), on the
  decisive p and on the analytic companion p (not floored).
One clean_holdout row per hypothesis id (parts in metrics); one pooled descriptive row for D-LIQCOST-0.

    LIQCOST_LEDGER_ROOT=<origin copy> LIQCOST_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 \\
        .venv/Scripts/python.exe -m ai_trader.research.liqcost.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import common as C

PRIMARY = "MEC-LQ-STOPSLIP"
SECONDARY = ("MEC-LQ-PEGCOST", "MEC-LQPX")
FAMILY = "DESKAUD"
ORIG = {"MEC-LQ-STOPSLIP": "STOPTAPE (AUD-STOPB-MID): mid p99 S 29.1 / 52.0 bp (Nov / Dec), illiquid 29.5 / 51.6; risk.yaml stop_slip_bps mid 25, illiquid 60",
        "MEC-LQ-PEGCOST": "COSTAUD (H-AUD-SLIPT-P): peg cost mid 3.17 / 3.35 bp, illiquid 3.98 / 4.20 bp vs the engine's 1.3 bp",
        "MEC-LQPX": "collector.rs:97 stores Bybit allLiquidation p as price; every desk USD sum is price x size"}
PREMISE = ("comparator", "liqgate", "stoptape", "costaud", "lqpx", "units", "pilot", "sanity", "pit")


def decide() -> dict:
    st, pg, px = C.load("res_stopslip.json"), C.load("res_pegcost.json"), C.load("res_lqpx.json")
    V = {}
    # primary: mid tier, Holm over tiers
    hm = st["holm_tiers"]
    arms = {}
    for nm in ("mid", "illiquid"):
        g = hm.get(nm) is not None and hm[nm] < 0.05
        a, b = st["tiers"][nm]["A"], st["tiers"][nm]["B"]
        arms[nm] = dict(zip(("A", "B", "overall"), C.two_seg(a["pass"] and g, a["fail"], b["pass"] and g, b["fail"]), strict=True))
    V[PRIMARY] = arms["mid"]
    dec = {PRIMARY: st["decisive"]["mid"], "MEC-LQ-PEGCOST": pg["decisive"], "MEC-LQPX": px["decisive"]}
    an = {PRIMARY: st["decisive_analytic"]["mid"], "MEC-LQ-PEGCOST": pg["decisive_analytic"], "MEC-LQPX": px["decisive_analytic"]}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    hp_an = C.holm({h: an[h] for h in SECONDARY})
    for h, r in (("MEC-LQ-PEGCOST", pg), ("MEC-LQPX", px)):
        g = hp[h] is not None and hp[h] < 0.05
        a, b = r["parts"]["A"], r["parts"]["B"]
        V[h] = dict(zip(("A", "B", "overall"), C.two_seg(a["pass"] and g, a["fail"], b["pass"] and g, b["fail"]), strict=True))
    return {"verdicts": V, "illiquid_arm": arms["illiquid"], "decisive": dec, "analytic": an, "holm_tiers": hm,
            "holm_tiers_analytic": st["holm_tiers_analytic"], "holm_secondaries": hp, "holm_secondaries_analytic": hp_an,
            "holm_programme_all3": C.holm(dec)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    env = os.environ.get("LIQCOST_LEDGER_ROOT")
    root = Path(env) if env else None
    fam = family_of(FAMILY, root=root)
    n_f, n_p = n_trials(fam, root=root), n_trials("PROGRAM", root=root)
    D["family"] = fam
    D["n_trials"] = {fam: n_f, "PROGRAM": n_p}
    D["sidak"] = {h: {"family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    from . import run as R

    R.registry()                                   # in-memory registry patch (LIQCOST_REGISTRY)
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"],
              "holm_tiers": V["holm_tiers"], "holm_secondaries": V["holm_secondaries"],
              "holm_secondaries_analytic": V["holm_secondaries_analytic"], "holm_programme_all3": V["holm_programme_all3"]}
    rows = [C.record("D-LIQCOST-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "repro_liqgate": {k: pr["liqgate"][k] for k in ("raw", "dedup", "no_print_hours", "no_print_by_part", "cluster_minutes")},
                      "repro_stoptape_p99": pr["stoptape"]["p99"], "repro_costaud_means": pr["costaud"]["tier_means"],
                      "lqpx_3_symbol_days": pr["lqpx"]["symbol_days"], "units": {k: pr["units"][k] for k in ("stop", "peg", "px")}},
                     note="LIQCOST step 0: every premise check passes (LIQGATE prints / coverage / clusters, STOPTAPE p99s, COSTAUD peg rows and means, c3 vs lake mid, PIT, sanity); descriptive")]
    res = {PRIMARY: C.load("res_stopslip.json"), "MEC-LQ-PEGCOST": C.load("res_pegcost.json"), "MEC-LQPX": C.load("res_lqpx.json")}
    for h in (PRIMARY, *SECONDARY):
        v = V["verdicts"][h]
        m = {**common, "source_numbers": ORIG[h], "family": FAMILY, "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "holm_p": V["holm_secondaries"].get(h) if h != PRIMARY else V["holm_tiers"].get("mid"),
             "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "segment_note": "clean_holdout only (post-cutoff, one Nov-Dec regime); internal split, not an LLM-cutoff holdout"}
        r = res[h]
        if h == PRIMARY:
            m["mid"] = {p: r["tiers"]["mid"][p] for p in C.PARTS}
            m["illiquid_arm"] = {"verdicts": V["illiquid_arm"], **{p: r["tiers"]["illiquid"][p] for p in C.PARTS}}
            m["budget_rule_inside"] = {nm: r["tiers"][nm]["budget_rule_inside"] for nm in ("mid", "illiquid")}
        else:
            m["part_A"], m["part_B"] = r["parts"]["A"], r["parts"]["B"]
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"LIQCOST {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:4000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["verdict"])
