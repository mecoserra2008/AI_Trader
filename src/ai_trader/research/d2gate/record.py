"""D2GATE verdicts and result rows (block D2GATE in research/hypotheses.yaml).

Rules (registered):
- Segment rule for AUD-D2-TAIL and each secondary: passes iff RR >= 1.5 and lb95 > 1.2 (release-cluster bootstrap);
  fails iff ub95 < 1.2.
- llm_in_sample supports iff it passes, contradicts iff it fails; clean_holdout supports iff IS supports and HO passes,
  contradicts iff HO fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive.
- Holm over the three secondaries (AUD-D2-TAIL-FOMC, -0830, -UNC) on the decisive p (the larger segment bootstrap p);
  programme Holm over all four; Sidak at ledger n_trials(FORECAST) and n_trials('PROGRAM') on the decisive and the
  analytic (GLM) p (reported, not the verdict).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2gate.record record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C
from . import stats as ST

PREMISE = ("comparator", "lm", "counts", "sanity", "power")
IDS = {"AUD-D2-TAIL": "primary", "AUD-D2-TAIL-FOMC": "fomc", "AUD-D2-TAIL-0830": "0830", "AUD-D2-TAIL-UNC": "unc"}


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def decide() -> dict:
    res = C.load("res_d2gate.json")
    V, dec, an = {}, {}, {}
    for h, key in IDS.items():
        a, b = res["segments"]["IS"][key], res["segments"]["HO"][key]
        V[h] = dict(zip(("A", "B", "overall"), ST.two_part(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
        dec[h] = max(a["p"], b["p"])
        an[h] = max((a.get("glm") or {}).get("p_an", 1.0) or 1.0, (b.get("glm") or {}).get("p_an", 1.0) or 1.0)
    sec = [h for h in IDS if h != "AUD-D2-TAIL"]
    return {"verdicts": V, "decisive": dec, "analytic": an, "holm_secondaries": ST.holm({k: dec[k] for k in sec}),
            "holm_secondaries_analytic": ST.holm({k: an[k] for k in sec}), "programme_holm": ST.holm(dec),
            "programme_holm_analytic": ST.holm(an)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fam = family_of("DESKAUD", root=root)
    n = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    D["family_ledger"], D["n_trials"] = fam, n
    D["sidak"] = {h: {"family": ST.sidak(p, n[fam]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": ST.sidak(p, n[fam]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def _slim(r: dict) -> dict:
    return {k: r.get(k) for k in ("rr", "lb95", "ub95", "p", "p_opp", "pass", "fail", "pairs", "releases", "coins", "J", "N", "B", "M",
                                  "rate_rel", "rate_base", "se_ln_rr", "glm")}


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    res = C.load("res_d2gate.json")
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family_ledger": V["family_ledger"],
              "programme_holm": V["programme_holm"], "programme_holm_analytic": V["programme_holm_analytic"],
              "holm_secondaries": V["holm_secondaries"], "holm_secondaries_analytic": V["holm_secondaries_analytic"]}
    rows = [C.record("D-D2GATE-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "constants": pr["comparator"]["constants"], "journal": {k: pr["comparator"]["journal"][k] for k in ("decisions", "mismatches")},
                      "ny_clock": pr["comparator"]["ny_clock"], "verdict_universe": pr["counts"]["verdict_universe"],
                      "power": {k: pr["power"][k] for k in ("IS", "HO")}, "y_vs_window_flag_agreement": res["y_vs_window_flag_agreement"]},
                     note="D2GATE step 0: premise checks pass (gate constants and windows reproduced, LM flags = the window replay and REPL-2); descriptive")]
    for h, key in IDS.items():
        v = V["verdicts"][h]
        for s, segname, verdict in (("IS", "llm_in_sample", v["A"]), ("HO", "clean_holdout", v["B"])):
            seg = res["segments"][s]
            m = {**common, "family": "DESKAUD", "overall": v["overall"], "segment_verdict": verdict, "decisive_p": V["decisive"][h],
                 "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "segment": _slim(seg[key])}
            if h == "AUD-D2-TAIL":
                a = seg["arms"]
                m["arms"] = {"d2_window_positive_control": _slim(a["d2_window_positive_control"]), "late_90_150": _slim(a["late_90_150"]),
                             "cpi": _slim(a["cpi"]), "nfp": _slim(a["nfp"]), "btc": _slim(a["btc"]), "profile": a["profile"],
                             "d3_coverage": a["d3_coverage"]}
            rows.append(C.record(h, segname, verdict, m, note=f"D2GATE {h} {segname}: {verdict} (overall {v['overall']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:5000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
