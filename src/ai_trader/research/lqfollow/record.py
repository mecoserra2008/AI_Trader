"""LQFOLLOW verdicts and result rows (block LQFOLLOW in research/hypotheses.yaml). AUD-LQMAP-MMR is clean_holdout only
(post-cutoff, one Nov-Dec regime) with LIQMAP's internal snapshot split: one clean_holdout row with the part verdicts in
metrics, plus a pooled descriptive row for D-LQFOLLOW-0.

Rule (registered): a part passes iff the UTC-day bootstrap lb95 of Delta = d(own) - d(flat) > 0, p < 0.05 and Delta >=
0.10 ln units; it fails iff ub95 < 0.10; fewer than 30 matched events per version or 5 days gives no verdict. tfrisk
two-part rule. Decisive p = the larger part p. Harsh readings: Sidak at ledger.n_trials(FORECAST) (DESKAUD maps to it) and
n_trials('PROGRAM') on the decisive and analytic p. The proxy / own_cap arms and the cuts are descriptive (no verdict).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.lqfollow.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C

HID = "AUD-LQMAP-MMR"
FAMILY = "DESKAUD"


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel, "origin/main"), encoding="utf-8", newline="\n")
    return r


def _p(x) -> float:
    return 1.0 if x is None else float(x)


def decide(res: dict | None = None) -> dict:
    res = C.load("res_primary.json") if res is None else res
    a, b = res["arms"]["own"]["A"], res["arms"]["own"]["B"]
    va, vb, ov = C.two_part(a["pass"], a["fail"], b["pass"], b["fail"])
    return {"verdict": {"A": va, "B": vb, "overall": ov}, "decisive_p": max(_p(a["p"]), _p(b["p"])),
            "analytic_p": max(_p(a["analytic"]["p"]), _p(b["analytic"]["p"]))}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    V = decide()
    root = origin_root()
    fam = family_of(FAMILY, root=root)
    n = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    V |= {"family_ledger": fam, "n_trials": n,
          "sidak": {"family": C.sidak(V["decisive_p"], n[fam]), "program": C.sidak(V["decisive_p"], n["PROGRAM"])},
          "analytic_sidak": {"family": C.sidak(V["analytic_p"], n[fam]), "program": C.sidak(V["analytic_p"], n["PROGRAM"])}}
    C.save("verdicts.json", V)
    return V


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    res = C.load("res_primary.json")
    pr = {p: C.load(f"premise_{p}.json") for p in C.PREMISE_STEPS}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"],
              "segment_note": "clean_holdout only (post-cutoff, one Nov-Dec regime); LIQMAP's snapshot split at 2026-12-19, not an LLM-cutoff holdout"}
    rows = [C.record("D-LQFOLLOW-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "replay": pr["comparator"]["replay"], "power": pr["counts"]["arms"]["own"]["power"],
                      "discordance": pr["counts"]["arms"]["own"]["discordance"]},
                     note="LQFOLLOW step 0: premise checks pass (LIQMAP's replay and H-REP-LQ4F reproduced; live liq_map replays the printed maps); descriptive")]
    v = V["verdict"]
    m = {**common, "family": FAMILY, "family_ledger": V["family_ledger"], "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
         "decisive_p": V["decisive_p"], "sidak": V["sidak"], "analytic": {"p": V["analytic_p"], **V["analytic_sidak"]},
         "part_A": res["arms"]["own"]["A"], "part_B": res["arms"]["own"]["B"],
         "descriptive": {"proxy_arm": res["arms"]["proxy"], "own_cap_arm": res["arms"]["own_cap"], "cuts": res["cuts"],
                         "flat_all_hours": res["flat_all_hours"]}}
    rows.append(C.record(HID, "clean_holdout", v["overall"], m, note=f"LQFOLLOW {HID}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
