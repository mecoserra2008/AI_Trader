"""DRVEXT record step (bookkeeping, added after the registration; the registered statistic is run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.drvext.record '{"premise": "...", ...}'

Three rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-DRVEXT-P pooled
(descriptive), MEC-DRVEXT-R72 llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/drvext/res.json; data/research/drvext/premise.json; data/research/drvext/premise_a.json; data/research/drvext/premise_b.json; "
        "data/research/drvext/premise_nulls.json; research/reports/drvext_2027-01-02.md")


def main(commits: dict) -> list[dict]:
    pr, pa, pb, r = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-DRVEXT-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "descriptive": True, "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"],
        "check_detail": pr["checks"], "rb1_edge20": pa["rb1_edge20"], "rb1_oiexh_equal": {e: v["equal"] for e, v in pa["rb1_oiexh"].items()},
        "r72_equals_oiexh": pa["r72_equals_oiexh"], "rb1_replica": {k: v for k, v in pa["rb1_replica"].items() if k != "mismatch"},
        "rb1_cards": {"named": [{k: x[k] for k in ("file", "symbol", "side", "equal")} for x in pb["named"]],
                      "all_open_cards": {k: v for k, v in pb["all_open_cards"].items() if k != "mismatch"}},
        "counts": pa["counts"], "firing": pa["firing"], "thresholds_mec": {e: pa["null_mec"][e]["design_t"] for e in C.SEGS},
        "oiexh_symmetric_lines": {e: pa["null_mec"][e]["oiexh_symmetric_lines"] for e in C.SEGS},
        "raw_placebo_rates": {e: {k: pa["null_mec"][e][k] for k in ("raw_placebo", "raw_placebo_ood", "raw_placebo_under_oiexh_symmetric_lines")} for e in C.SEGS},
        "ideation_perm_false_rates": {e: pa["null_mec"][e]["ideation_perm_on_raw_placebo"] for e in C.SEGS},
        "bare_normal_t_false_rates": {e: pa["null_mec"][e]["bare_normal_t_on_raw_placebo"] for e in C.SEGS},
        "power_mec": {e: {k: v for k, v in pr["power_mec"][e].items() if "family" not in k} if isinstance(pr["power_mec"][e], dict) else pr["power_mec"][e]
                      for e in pr["power_mec"]}, "ip1": pr["ip1"]},
        note="DRVEXT premise outputs (descriptive): RB-1 exact (EDGE20's trades, OIEXH's state counts and R72, the card's driver point on 1,381 stored cards "
             "and 400 history points); counts by point; the point fires on every closed winner; calibrated t lines (amendment A1: the raw placebo family "
             "also one-sided); the ideation's within-trade permutation and a bare t false-pass on placebo worlds.",
        data=DATA, registry=reg)]
    mult = r["multiplicity"]
    hid = "MEC-DRVEXT-R72"
    v = r["verdicts"][hid]
    for seg, eras in (("llm_in_sample", ("E1", "E2", "E3")), ("clean_holdout", ("HO",))):
        m = {**base, "cells": {e: r["mec"][e] for e in eras}, "companions": {e: r["companions"][e] for e in eras}, "is_eras": list(C.IS),
             "arm_eras": ["E1"] if seg == "llm_in_sample" else [], "multiplicity": mult, "prior": C.PRIOR[hid], "family": C.FAMILY[hid],
             "kind": C.KIND[hid], "tier3a": False}
        rows.append(C.record(hid, seg, v[seg], m, note=f"DRVEXT {hid} {seg} (drvext.run; premise lines)", data=DATA, registry=reg))
    return rows


if __name__ == "__main__":
    out = main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    print(len(out), "rows")
