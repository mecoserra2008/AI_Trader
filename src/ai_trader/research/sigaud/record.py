"""SIGAUD verdicts and result rows (block SIGAUD in research/hypotheses.yaml).

Rules (registered):
- TRT-SIGBIAS (primary; two segments): a segment passes iff the coin-permutation p of the partial Spearman < 0.05 and
  rho >= 0.2; fails iff the Fisher one-sided p of rho < 0.2 is < 0.05.
- AUD-SIG-YOUNG (two segments): a segment passes iff the day-bootstrap p(mean d > 0) < 0.05 and mean d > 0; fails iff
  p(mean d < 0) < 0.05.
- AUD-XSV3-Q90 (clean holdout, Part A / Part B): a part passes iff lb95 > 0.10, e >= 0.13 and p < 0.05; fails iff
  ub95 < 0.13.
- Segment / part logic: A (llm_in_sample) supports iff it passes, contradicts iff it fails; B (clean_holdout) supports
  iff A supports and B passes, contradicts iff B fails; overall supports iff both support, contradicts iff either does.
- Holm over the two secondaries (AUD-XSV3-Q90, AUD-SIG-YOUNG) on the decisive p (the larger part / segment p);
  programme Holm over all three; Sidak at ledger n_trials(FORECAST) and n_trials('PROGRAM') on the decisive and the
  analytic p (reported, not the verdict).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sigaud.record record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C
from . import stats as ST

PREMISE = ("comparator", "counts", "sanity", "power")


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def decide() -> dict:
    sb, xs, yg = C.load("res_sigbias.json"), C.load("res_xsv3.json"), C.load("res_young.json")
    V, dec, an = {}, {}, {}
    a, b = sb["segments"]["IS"]["primary"], sb["segments"]["HO"]["primary"]
    V["TRT-SIGBIAS"] = dict(zip(("A", "B", "overall"), ST.two_part(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    dec["TRT-SIGBIAS"] = max(x["p_perm"] if x["p_perm"] is not None else 1.0 for x in (a, b))
    an["TRT-SIGBIAS"] = max((x.get("fisher") or {}).get("p_pos") or 1.0 for x in (a, b))
    a, b = yg["segments"]["IS"]["primary"], yg["segments"]["HO"]["primary"]
    V["AUD-SIG-YOUNG"] = dict(zip(("A", "B", "overall"), ST.two_part(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    dec["AUD-SIG-YOUNG"] = max(x.get("p_pos") or 1.0 for x in (a, b))
    an["AUD-SIG-YOUNG"] = max(x.get("p_an") or 1.0 for x in (a, b))
    a, b = xs["parts"]["A"]["primary_4h"], xs["parts"]["B"]["primary_4h"]
    V["AUD-XSV3-Q90"] = dict(zip(("A", "B", "overall"), ST.two_part(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    dec["AUD-XSV3-Q90"] = max(x.get("p") or 1.0 for x in (a, b))
    an["AUD-XSV3-Q90"] = max(x.get("p_an") or 1.0 for x in (a, b))
    sec = {k: dec[k] for k in ("AUD-XSV3-Q90", "AUD-SIG-YOUNG")}
    return {"verdicts": V, "decisive": dec, "analytic": an, "holm_secondaries": ST.holm(sec),
            "holm_secondaries_analytic": ST.holm({k: an[k] for k in sec}), "programme_holm": ST.holm(dec),
            "programme_holm_analytic": ST.holm(an)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fam = {"TRT-SIGBIAS": family_of("TRAIT", root=root), "AUD-XSV3-Q90": family_of("DESKAUD", root=root),
           "AUD-SIG-YOUNG": family_of("DESKAUD", root=root)}
    n = {f: n_trials(f, root=root) for f in set(fam.values())}
    n["PROGRAM"] = n_trials("PROGRAM", root=root)
    D["family_ledger"], D["n_trials"] = fam, n
    D["sidak"] = {h: {"family": ST.sidak(p, n[fam[h]]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": ST.sidak(p, n[fam[h]]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family_ledger": V["family_ledger"],
              "programme_holm": V["programme_holm"], "programme_holm_analytic": V["programme_holm_analytic"],
              "holm_secondaries": V["holm_secondaries"], "holm_secondaries_analytic": V["holm_secondaries_analytic"]}
    rows = [C.record("D-SIGAUD-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "house_sigma": pr["comparator"]["house_sigma"], "printed_vs_journal": pr["comparator"]["printed_vs_journal"],
                      "sigbias_eligible": pr["counts"]["sigbias_eligible"], "young": pr["counts"]["young"],
                      "xsv3_counts": {k: pr["counts"]["xsv3"][k] for k in ("A", "B", "snapshots", "logged_minus_S_min")},
                      "power": {k: v for k, v in pr["power"].items() if k != "checks"}},
                     note="SIGAUD step 0: premise checks pass (house sigma reproduced, printed q90 = journal, close_ref = lake); descriptive")]
    sb, xs, yg = C.load("res_sigbias.json"), C.load("res_xsv3.json"), C.load("res_young.json")
    for h, res, fam in (("TRT-SIGBIAS", sb, "TRAIT"), ("AUD-SIG-YOUNG", yg, "DESKAUD")):
        v = V["verdicts"][h]
        for s, segname, verdict in (("IS", "llm_in_sample", v["A"]), ("HO", "clean_holdout", v["B"])):
            m = {**common, "family": fam, "overall": v["overall"], "segment_verdict": verdict, "decisive_p": V["decisive"][h],
                 "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "segment": res["segments"][s]}
            rows.append(C.record(h, segname, verdict, m, note=f"SIGAUD {h} {segname}: {verdict} (overall {v['overall']})"))
    h = "AUD-XSV3-Q90"
    v = V["verdicts"][h]
    m = {**common, "family": "DESKAUD", "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
         "decisive_p": V["decisive"][h], "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
         "part_A": xs["parts"]["A"], "part_B": xs["parts"]["B"], "printed": xs["printed"],
         "segment_note": "clean_holdout only (post-cutoff, one regime); Part A / Part B internal split, not an LLM-cutoff holdout"}
    rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"SIGAUD {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:5000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
