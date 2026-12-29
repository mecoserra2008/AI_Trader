"""INFRAUD verdicts and result rows (block INFRAUD in research/hypotheses.yaml).

Rules (registered):
- MEC-COL-STALL (primary): a part passes iff its gate holds (>= 2,000 eligible symbol-hours on >= 10 days), the symbol-day
  cluster bootstrap lb95 of the event share > 0.5 % and its p < 0.05; it fails iff the gate holds and ub95 < 0.5 %.
- MEC-COL-STALL-LV (the only active secondary; Holm over the active secondaries = its raw p): the same rule with the
  Holm-adjusted p.
- Two-part ids: Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
  contradicts iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive.
- Harsh readings: Sidak at ledger.n_trials(FORECAST) and n_trials('PROGRAM') from an origin copy of the ledger, on the
  decisive p (the larger of the two parts' p) and on the analytic companion p.
One clean_holdout row per hypothesis id (parts in metrics); one pooled descriptive row for D-INFRAUD-0. The later reads
(-L) get no row now.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.infraud.record record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C
from . import stall as ST

PRIMARY, SECONDARY = "MEC-COL-STALL", "MEC-COL-STALL-LV"
PREMISE = ("comparator", "connections", "liveness", "liquid", "counts", "power", "sanity", "pit")


def holm(p: dict) -> dict:
    items = sorted(((v, k) for k, v in p.items() if v is not None))
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sidak(p, n: int):
    return None if p is None else float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


def origin_root() -> Path:
    """An origin copy of the files ai_trader.research.ledger reads (the working tree lags origin)."""
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def decide() -> dict:
    pr, se = C.load("res_primary.json"), C.load("res_secondary.json")
    dec = {PRIMARY: max(pr["parts"][q]["p"] for q in "AB"), SECONDARY: max(se["parts"][q]["p"] for q in "AB")}
    an = {PRIMARY: max(pr["parts"][q]["p_an"] for q in "AB"), SECONDARY: max(se["parts"][q]["p_an"] for q in "AB")}
    hp = holm({SECONDARY: dec[SECONDARY]})
    V = {}
    a, b = pr["parts"]["A"], pr["parts"]["B"]
    V[PRIMARY] = dict(zip(("A", "B", "overall"), ST.two_seg(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    # Correction after the registration, before recording (disclosed): the registered part rule uses the part's
    # Holm-adjusted p ("a part passes iff its gate holds, lb95 > 0.005 and the Holm-adjusted p < 0.05"). The frozen
    # version gated both parts on the decisive p (the larger part p), which would have turned a passing Part A into
    # 'inconclusive'. Holm over the active secondaries is MEC-COL-STALL-LV alone, so the part's adjusted p = its raw p.
    a, b = se["parts"]["A"], se["parts"]["B"]
    ga, gb = holm({SECONDARY: a["p"]})[SECONDARY] < 0.05, holm({SECONDARY: b["p"]})[SECONDARY] < 0.05
    V[SECONDARY] = dict(zip(("A", "B", "overall"), ST.two_seg(a["pass"] and ga, a["fail"], b["pass"] and gb, b["fail"]), strict=True))
    return {"verdicts": V, "decisive": dec, "analytic": an, "holm_secondaries": hp, "holm_secondaries_analytic": holm({SECONDARY: an[SECONDARY]}),
            "holm_part_p_secondary": {"A": a["p"], "B": b["p"]}, "correction": "secondary part rule uses the part's Holm p (see record.decide)"}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fam = family_of("DESKAUD", root=root)
    n = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    D["family"], D["n_trials"] = fam, n
    D["sidak"] = {h: {"family": sidak(p, n[fam]), "program": sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": sidak(p, n[fam]), "program": sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    # per part (descriptive harsh readings; the decisive p is the larger part p)
    res = {PRIMARY: C.load("res_primary.json"), SECONDARY: C.load("res_secondary.json")}
    D["sidak_parts"] = {h: {q: {"p": r["parts"][q]["p"], "p_an": r["parts"][q]["p_an"],
                                "family": sidak(r["parts"][q]["p"], n[fam]), "program": sidak(r["parts"][q]["p"], n["PROGRAM"]),
                                "an_family": sidak(r["parts"][q]["p_an"], n[fam]), "an_program": sidak(r["parts"][q]["p_an"], n["PROGRAM"])}
                            for q in "AB"} for h, r in res.items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family_ledger": V["family"],
              "holm_secondaries": V["holm_secondaries"], "holm_secondaries_analytic": V["holm_secondaries_analytic"],
              "segment_note": "clean_holdout only (post-cutoff Nov-Dec 2026, one regime); internal split Part A November / Part B December, not an LLM-cutoff holdout"}
    rows = [C.record("D-INFRAUD-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "primary_universe": pr["liquid"]["primary"], "counts": pr["counts"]["linear_liquid"], "power": pr["power"]["power"],
                      "liveness_minutes": pr["liveness"]["liveness_ok"]},
                     note="INFRAUD step 0: premise checks pass except power at deff 10 in Part A (IP-1 later reads registered); descriptive")]
    res = {PRIMARY: C.load("res_primary.json"), SECONDARY: C.load("res_secondary.json")}
    desc = C.load("res_desc.json")
    for h in (PRIMARY, SECONDARY):
        v = V["verdicts"][h]
        r = res[h]
        m = {**common, "family": "DESKAUD", "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "holm_p": V["holm_secondaries"].get(h, V["decisive"][h]),
             "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "sidak_parts": V["sidak_parts"][h],
             "holm_part_p_secondary": V["holm_part_p_secondary"] if h == SECONDARY else None, "correction": V["correction"] if h == SECONDARY else None,
             "part_A": r["parts"]["A"], "part_B": r["parts"]["B"], "run_lengths_ge2": r["run_lengths_ge2"],
             "concurrency": r["concurrency"], "by_build": r["by_build"], "by_connection": r["by_connection"]}
        if h == PRIMARY:
            m["descriptive"] = desc
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"INFRAUD {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:4000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["verdict"])
