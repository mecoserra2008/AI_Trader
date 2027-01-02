"""OIEXH record step (bookkeeping, added after the registration; the registered statistics are run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.oiexh.record '{"premise": "...", ...}'

Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-OIEXH-P pooled
(descriptive), MEC-OIEXH-R72 and OVL-OIEXH-EXIT-WS16 llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/oiexh/res.json; data/research/oiexh/premise.json; data/research/oiexh/premise_a.json; data/research/oiexh/premise_b.json; "
        "data/research/oiexh/premise_nulls.json; research/reports/oiexh_2027-01-02.md")


def main(commits: dict) -> list[dict]:
    pr, pa, pb, r = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-OIEXH-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "descriptive": True, "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"],
        "check_detail": pr["checks"], "rb1_edge20": pa["rb1_edge20"], "rb1_fcrowd": pa["rb1_fcrowd"], "rb1_replica": {k: v for k, v in pa["rb1_replica"].items() if k != "mismatch"},
        "rb1_cards": {"three": pb["three"], "all_open_cards": {k: v for k, v in pb["all_open_cards"].items() if k != "mismatch"}},
        "counts": pa["counts"], "overlay_counts": pa["overlay_counts"],
        "thresholds_mec": {e: pa["null_mec"][e]["design_t"] for e in C.SEGS}, "thresholds_ovl": {e: pa["null_ovl"][e]["design_t"] for e in C.SEGS},
        "ideation_perm_false_rates": {e: pa["null_mec"][e]["ideation_perm_on_raw_placebo"] for e in C.SEGS},
        "power_mec": pr["power_mec"], "power_ovl": {e: {k: v for k, v in pr["power_ovl"][e].items() if "family" not in k} for e in C.SEGS}, "ip1": pr["ip1"]},
        note="OIEXH premise outputs (descriptive): RB-1 exact (EDGE20's trades, FCROWD's firing counts, the card's OI block on 1,443 stored cards, the "
             "history replica on 400 points); counts by class; calibrated t lines (the ideation's within-trade permutation false-passes 23-30 %).",
        data=DATA, registry=reg)]
    mult = r["multiplicity"]
    for hid, key, cc in (("MEC-OIEXH-R72", "mec", "mec_companions"), ("OVL-OIEXH-EXIT-WS16", "ovl", "ovl_companions")):
        v = r["verdicts"][hid]
        for seg, eras in (("llm_in_sample", ("E1", "E2", "E3")), ("clean_holdout", ("HO",))):
            m = {**base, "cells": {e: r[key][e] for e in eras}, "companions": {e: r[cc][e] for e in eras}, "is_eras": list(C.IS),
                 "arm_eras": ["E1"] if seg == "llm_in_sample" else [], "multiplicity": {"p": mult["p"][hid], "holm": mult["holm"].get(hid),
                 "sidak": mult["sidak"][hid], "N": mult["N"]}, "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "kind": C.KIND[hid], "tier3a": False}
            rows.append(C.record(hid, seg, v[seg], m, note=f"OIEXH {hid} {seg} (oiexh.run; premise lines)", data=DATA, registry=reg))
    return rows


if __name__ == "__main__":
    out = main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    print(len(out), "rows")
