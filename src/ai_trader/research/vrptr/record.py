"""VRPTR record step (bookkeeping, added after the registration; the registered statistics are run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vrptr.record '{"premise": "...", ...}'

Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-VRPTR-P pooled
(descriptive), MEC-IVTS-TRGATE and OVL-IVTS-GATE llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/vrptr/res.json; data/research/vrptr/premise.json; data/research/vrptr/premise_r.json; data/research/vrptr/premise_a.json; "
        "data/research/vrptr/premise_g.json; data/research/vrptr/premise_nulls.json; data/research/vrptr/premise_nulls_g.json; "
        "data/research/vrptr/states.parquet; research/reports/vrptr_2027-01-02.md")


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("d", "w")}
    return x


def main(commits: dict) -> list[dict]:
    pr, prr, pa, pg, r = (C.load(n) for n in ("premise.json", "premise_r.json", "premise_a.json", "premise_g.json", "res.json"))
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-VRPTR-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "descriptive": True, "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"],
        "check_detail": pr["checks"], "rb1_w1": prr["w1_rebuild"], "rb1_w1_vs_o6f": prr["w1_vs_o6f"],
        "rb1_dvol": {k: v for k, v in prr["dvol"].items() if k != "adjust_counts"}, "rr25_history": {k: v for k, v in prr["rr25"].items() if k != "adjust_counts"},
        "rb1_edge20": pa["rb1_edge20"], "rb1_oiexh_equal": {e: v["equal"] for e, v in pa["rb1_oiexh"].items()},
        "rb1_sideh_pilot_equal": {s: {e: v["equal"] for e, v in d.items()} for s, d in pa["rb1_sideh_pilot"].items()},
        "r72_replica_equals_oiexh": pa["r72_replica_equals_oiexh"], "coverage": pa["coverage"], "persistence": pa["persistence"], "counts": pa["counts"],
        "thresholds_mec": {e: v.get("design_t") for e, v in pa["null_mec"].items()}, "thresholds_ovl": {k: v["design_t"] for k, v in pg["null_ovl"].items()},
        "mec_null_rates": {e: {k: v.get(k) for k in ("raw_placebo", "raw_placebo_ood", "rw", "rw_ood", "ood_resampled", "bare_normal_t", "rw_under_drvext_lines")}
                           for e, v in pa["null_mec"].items() if not v.get("skipped")},
        "ovl_null_rates": {k: {kk: v[kk] for kk in ("in_design", "ood", "bare_normal_t", "bare_D_gt_0")} for k, v in pg["null_ovl"].items()},
        "gate": pg["gate"], "placebo_on_fraction": pg["placebo_on_fraction"], "real_on_fraction": pg["real_on_fraction"],
        "power_mec": {e: ({k: v for k, v in pa["power_mec"][e].items() if "family" not in k} if isinstance(pa["power_mec"][e], dict) else pa["power_mec"][e])
                      for e in pa["power_mec"]},
        "power_ovl": {k: ({kk: vv for kk, vv in v.items() if kk != "by_family"} if isinstance(v, dict) else v) for k, v in pg["power_ovl"].items()},
        "ip1": pr["ip1"]},
        note="VRPTR premise outputs (descriptive): RB-1 exact (OPTREL's w1 rebuilt by O6F's estimator, the lake DVOL vs FEEDQA's frozen input and "
             "DCHK19b's late keys under the W view, EDGE20's trades, SIDEH's pilot counts, OIEXH's state counts and R72); the front-end states built "
             "point in time; coverage per era; calibrated t lines for both ids (amendment A1: RW worlds 150 -> 400); IP-1 power.",
        data=DATA, registry=reg)]
    mult = r["multiplicity"]
    for hid, key, is_cells in (("MEC-IVTS-TRGATE", "mec", ("A2020", "E1", "E2", "E3")), ("OVL-IVTS-GATE", "ovl", ("E1", "E2", "E3", "IS"))):
        res = r[key]
        v = res["verdict"]
        for seg, cells in (("llm_in_sample", is_cells), ("clean_holdout", ("HO",))):
            m = {**base, "cells": {e: res["cells"].get(e) for e in cells}, "multiplicity": mult, "prior": C.PRIOR[hid], "family": C.FAMILY[hid],
                 "kind": C.KIND[hid], "tier3a": bool(r["tier3a"].get(hid)) if seg == "clean_holdout" else False}
            if key == "mec":
                m["companions"] = {e: res["companions"].get(e) for e in cells}
                m["is_eras"] = list(C.IS)
            else:
                m["desc"] = {e: res["desc"].get(e) for e in cells if e in res["desc"]}
                m["arms"] = res["arms"]
            rows.append(C.record(hid, seg, v[seg], _strip(m), note=f"VRPTR {hid} {seg} (vrptr.run; premise lines)", data=DATA, registry=reg))
    return rows


if __name__ == "__main__":
    out = main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    print(len(out), "rows")
