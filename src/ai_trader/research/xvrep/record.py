"""XVREP verdicts and result rows (block XVREP, research/hypotheses_pending/XVREP.yaml).

H-MEC-TPWICK (crypto, +1h), per part: pass iff p_reg < 0.05 (Delta > 0.10 by the day-cluster bootstrap); fail iff p_opp < 0.05
(Delta < 0.10). Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
contradicts iff B fails; overall supports iff both, contradicts iff either. It is the block's only id tested now (REP-FREAD-TF
void by its own rule, REP-FREAD-XV data-blocked), so Holm is over a set of one. Decisive p = the larger part p. One
clean_holdout row, parts in the metrics. Harsh readings: Sidak at ledger.n_trials(family of DESKAUD) and ('PROGRAM') from
origin's ledger (XVREP_LEDGER_ROOT), on the bootstrap p and on the analytic companion (delta method, day-clustered).

    XVREP_LEDGER_ROOT=<copy of origin> PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xvrep.record verdicts|record <reg> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ai_trader.research.xvrep import common as C

ORIG = "H-MEC-WICK (stop side, crypto, +1h): P(safe) last-only 0.80 / 0.80 vs both 0.47 / 0.54; Delta 0.33 [0.27, 0.38] (A) / 0.26 [0.24, 0.29] (B)"


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    R = C.load("res_tpwick.json")["crypto"]
    seg = {}
    for p in ("A", "B"):
        x = R[p].get("plus1h")
        seg[p] = {"pass": bool(x and x["p_reg"] < 0.05), "fail": bool(x and x["p_opp"] < 0.05), "p": x["p_reg"] if x else 1.0,
                  "p_an": (x.get("p_analytic") if x else None) or 1.0}
    va, vb, ov = C.two_seg(seg["A"]["pass"], seg["A"]["fail"], seg["B"]["pass"], seg["B"]["fail"])
    dec, an = max(s["p"] for s in seg.values()), max(s["p_an"] for s in seg.values())
    env = os.environ.get("XVREP_LEDGER_ROOT")
    root = Path(env) if env else None
    fam = family_of("DESKAUD", root=root)
    n_f, n_p = n_trials(fam, root=root), n_trials("PROGRAM", root=root)
    D = {"segments": seg, "verdicts": {"A": va, "B": vb, "overall": ov}, "decisive": dec, "analytic": an, "family": fam,
         "n_trials": {fam: n_f, "PROGRAM": n_p}, "sidak": {"family": C.sidak(dec, n_f), "program": C.sidak(dec, n_p)},
         "analytic_sidak": {"p": an, "family": C.sidak(an, n_f), "program": C.sidak(an, n_p)}}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    V = verdicts()
    R = C.load("res_tpwick.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("tradfi", "tfnew", "xv", "tp", "pit")}
    common = {"programme": "XVREP", "registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"]}
    rows = [C.record("D-XVREP-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "void_rep_fread_tf": pr["tradfi"]["counts"]["void_rule"], "new_tradfi_origins": {k: pr["tfnew"]["counts"][k] for k in ("origins", "extreme_nonzero")},
                      "data_blocked": {"REP-FREAD-XV": pr["xv"]["counts"]["decision"]}},
                     note="XVREP step 0: reproductions and PIT checks pass; REP-FREAD-TF void by its own rule; REP-FREAD-XV data-blocked (descriptive)")]
    v = V["verdicts"]
    m = {**common, "source_survivor": "H-MEC-WICK", "source_numbers": ORIG, "family": "DESKAUD", "overall": v["overall"], "part_verdicts": {"A": v["A"], "B": v["B"]},
         "decisive_p": V["decisive"], "holm_p": V["decisive"], "sidak": V["sidak"], "analytic": V["analytic_sidak"], "segment_rule": V["segments"], **R}
    rows.append(C.record("H-MEC-TPWICK", "clean_holdout", v["overall"], m, note=f"XVREP H-MEC-TPWICK: {v['overall']} (Part A {v['A']}, Part B {v['B']})"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1))
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
