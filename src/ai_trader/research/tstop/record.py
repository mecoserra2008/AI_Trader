"""TSTOP record step (bookkeeping; the registered statistics are run.py's, frozen at the premise commit b2d4073).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstop.record notes.json

Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-TSTOP-P
pooled (descriptive), MEC-TSTOP-TRUTH and MEC-TSTOP-TRUTH-BY llm_in_sample / clean_holdout.
"""

from __future__ import annotations

from . import common as C

DATA = ("data/research/tstop/res.json; data/research/tstop/res_bn.json; data/research/tstop/res_by.json; data/research/tstop/premise.json; "
        "data/research/tstop/premise_a.json; data/research/tstop/premise_b.json; data/research/tstop/premise_c.json; data/research/tstop/premise_nulls.json; "
        "data/research/tstop/post_hoc.json; research/reports/tstop_2027-01-01.md")
COMMITS = {"premise_commit": "b2d4073", "registered_commit": "bcaaa13", "ledger_commit": "ad14081"}
KEEP = ("n", "closed_winners", "open_added", "open_excluded", "losers", "entry_days", "share_gt72", "hi", "lo", "pass", "contra", "p_null", "share_gt", "hold_q",
        "t80", "losers_hold", "r_after_72_share", "arm_censored_excluded", "arm_censored_all_long")


def _c(c: dict) -> dict:
    out = {k: c[k] for k in KEEP if k in c}
    for b in ("boot30", "boot1_miscalibrated"):
        if b in c:
            out[b] = {k: c[b][k] for k in ("q05", "q95", "blocks")}
    return out


def main(notes: dict) -> list[dict]:
    pr, r, bn, by = C.load("premise.json"), C.load("res.json"), C.load("res_bn.json"), C.load("res_by.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **COMMITS}
    n = {"FORECAST": r["n_FORECAST"], "PROGRAM": r["n_PROGRAM"]}
    rows = [C.record("D-TSTOP-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]), "rb1": pr["rb1"],
        "bn_cells": pr["bn"]["cells"], "by_cells": pr["by"]["cells"], "icc_rank_day": {"bn": pr["bn"]["icc_rank_day"], "by": pr["by"]["icc_rank_day"]},
        "bootstrap_calibration_failed": pr["ps1d"]["bootstrap_calibration_failed"]["table"],
        "thresholds": {k: {kk: v[kk] for kk in ("hi", "lo", "false_pass", "false_contra", "power")} for k, v in pr["ps1d"]["thresholds"].items()},
        "recovery": pr["ps1d"]["recovery"], "iid_day_coverage": pr["ps1d"]["iid_day_coverage"], "ip1": pr["ip1"],
        "amendments": ["1: the ideation's entry-day bootstrap (false pass up to 0.26, false contradiction up to 0.30 on real-noise rank worlds; 7- and 30-day "
                       "blocks also failed) replaced by per-cell design-null thresholds, verified on 60-day worlds"],
        "label_fix": "the ideation's '6-sigma winners' for STOPBN's 155 / 114 / 171 / 48 are live-stop exit-order winners"},
        note=notes["premise"], data=DATA, registry=reg)]
    for hid, res, keys, ho in (("MEC-TSTOP-TRUTH", bn, C.IS_ERAS, "HO"), ("MEC-TSTOP-TRUTH-BY", by, ("IS",), "HO")):
        for seg in ("llm_in_sample", "clean_holdout"):
            cells = {k: _c(res["cells"][k]) for k in (keys if seg == "llm_in_sample" else (ho,))}
            arms = {k: res[k] for k in ("arm_k3.96", "arm_stopbn_winners", "arm_k4.0", "is_pool_equal_weight") if k in res}
            rows.append(C.record(hid, seg, res["verdict"][seg], {
                **base, "kind": "mechanical", "prior": C.PRIOR[hid], "family": "DESKAUD", "ledger_family": r["ledger_family"], "n_trials": n,
                "p_IS": r["p_IS"][hid], "holm": r["holm"][hid], "sidak_FORECAST": r["sidak_FORECAST"][hid], "sidak_PROGRAM": r["sidak_PROGRAM"][hid],
                "segment_verdicts": {k: v for k, v in res["verdict"].items() if k != "cells"}, "cells": cells, "arms": arms,
                "premise_power_p0.60": {k: v["min"] for k, v in pr["ip1"]["power"].items()},
                "later_read": "MEC-TSTOP-TRUTH-L (ledger running_passive, lake)" if hid == "MEC-TSTOP-TRUTH" else "MEC-TSTOP-TRUTH-BY-L (ledger blocked: by1h refresh)"},
                note=notes[hid], data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    import json
    import sys

    main(json.loads(open(sys.argv[1], encoding="utf-8").read()))
