"""AUDIT3 verdicts and result rows (block AUDIT3 in research/hypotheses.yaml).

Rules (registered):
- AUD-XSV4-Q90 (primary; clean holdout, Part A / Part B by forecast hour; pinned lines only): a part passes iff e <= 0.07,
  ub95 < 0.10 and p(e < 0.10) < 0.05; it fails iff lb95 > 0.07. Supports iff both parts pass, contradicts iff both fail,
  else inconclusive.
- MEC-TFSTOPSLIP-SESS (secondary, post hoc re-test; Part A < 12-01 <= Part B): a part passes iff the median per-perp p90
  ratio cash / off >= 1.5, lb95 > 1.1 and p(ratio <= 1.1) < 0.05; it fails iff ub95 < 1.5. Supports iff both parts pass,
  contradicts iff both fail, else inconclusive.
- Decisive p = the larger part p; analytic companion = the larger part analytic p (CR1 normal / exact sign test).
- The primary is read raw; the secondary alone (Holm over one id = raw); programme Holm over both; Sidak at ledger
  n_trials(family) and n_trials('PROGRAM') on the decisive and the analytic p (reported, not the verdict).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.audit3.record record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C
from . import stats as ST

PREMISE = ("comparator", "comparator_tf", "counts", "sanity", "power", "pins")
FAMILY = {"AUD-XSV4-Q90": "DESKAUD", "MEC-TFSTOPSLIP-SESS": "execution"}


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def decide() -> dict:
    xs, tf = C.load("res_xsv4.json"), C.load("res_tfstop.json")
    V, dec, an = {}, {}, {}
    a, b = xs["parts"]["A"]["primary_1h_q90"], xs["parts"]["B"]["primary_1h_q90"]
    V["AUD-XSV4-Q90"] = dict(zip(("A", "B", "overall"), ST.both_parts(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    dec["AUD-XSV4-Q90"] = max(x.get("p_lo") or 1.0 for x in (a, b))
    an["AUD-XSV4-Q90"] = max(x.get("p_lo_an") or 1.0 for x in (a, b))
    a, b = tf["parts"]["A"]["primary_p90"], tf["parts"]["B"]["primary_p90"]
    V["MEC-TFSTOPSLIP-SESS"] = dict(zip(("A", "B", "overall"), ST.both_parts(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    dec["MEC-TFSTOPSLIP-SESS"] = max(x.get("p") or 1.0 for x in (a, b))
    an["MEC-TFSTOPSLIP-SESS"] = max(x.get("p_an") or 1.0 for x in (a, b))
    return {"verdicts": V, "decisive": dec, "analytic": an, "programme_holm": ST.holm(dec), "programme_holm_analytic": ST.holm(an)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fam = {h: family_of(lbl, root=root) for h, lbl in FAMILY.items()}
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
              "segment_note": "clean_holdout only (post-cutoff, one regime); Part A / Part B internal split, not an LLM-cutoff holdout"}
    rows = [C.record("D-AUDIT3-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "pin": {k: v for k, v in pr["comparator"]["pin"].items() if k != "duplicate_detail"},
                      "printed_cards": len(pr["comparator"]["printed"]), "cache_vs_lake": pr["comparator"]["cache_vs_lake"],
                      "costsess_rebuild": pr["comparator_tf"]["costsess_rebuild"]["rebuilt"], "sessions": pr["comparator_tf"]["sessions"],
                      "counts": {"xs": pr["counts"]["xs"], "tf": pr["counts"]["tf"], "stale_arm": pr["counts"]["stale_arm"]},
                      "power": {k: v for k, v in pr["power"].items() if k != "checks"}, "later_feed": pr["pins"]["feed"]},
                     note="AUDIT3 step 0: premise checks pass (printed card = journal, D-XSV4-PIN recomputed, cache = lake, COSTSESS stop arm rebuilt); descriptive")]
    xs, tf = C.load("res_xsv4.json"), C.load("res_tfstop.json")
    for h, res, key in (("AUD-XSV4-Q90", xs, "parts"), ("MEC-TFSTOPSLIP-SESS", tf, "parts")):
        v = V["verdicts"][h]
        m = {**common, "family": FAMILY[h], "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "part_A": res[key]["A"], "part_B": res[key]["B"]}
        if h == "AUD-XSV4-Q90":
            m["printed"] = xs["printed"]
        else:
            m["pooled_all"] = tf["parts"]["all"]
            m["post_hoc"] = "re-test on the same COSTAUD rows that COSTSESS's descriptive arm used (SPYUSDT now excluded); prior capped 0.03"
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"AUDIT3 {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:5000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
