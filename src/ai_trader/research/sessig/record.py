"""SESSIG verdicts and result rows (block SESSIG in research/hypotheses.yaml).

Rules (registered): per id and segment the rule in run.py; two_part: llm_in_sample supports iff it passes, contradicts iff
it fails; clean_holdout supports iff IS supports and HO passes, contradicts iff HO fails; overall supports iff both
support, contradicts iff either contradicts. TRT-TFSESS (clean holdout only, Part A -> Part B): supports iff it passes,
contradicts iff it fails. A segment that carries the proxy void flag (premise_proxy is_void_flag) is recorded with
`void_flag: true` in metrics (verdict unchanged by rule, flagged). Harsh readings: Sidak at ledger.n_trials(family) and
n_trials('PROGRAM') on the decisive p (the larger segment Holm p) and on the analytic companion; programme Holm over the
five primaries. One row per segment for the two-segment ids, one clean_holdout row for TRT-TFSESS, one pooled descriptive
row for D-SESSIG-0. The later read TRT-TFSESS-L gets no row now.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sessig.record record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C
from . import stats as ST
from .run import IDS, PREMISE

TWO_SEG = {"AUD-TFSTOP-HIT": ("res_hit.json", "4h"), "AUD-TFSTOP-SESS": ("res_sess.json", "ratio"),
           "AUD-SIG-TF4H": ("res_tf4h.json", "cash2h"), "MEC-TFWKND-GAP": ("res_wknd.json", "monday")}
FAMILY = {"AUD-TFSTOP-HIT": "DESKAUD", "AUD-TFSTOP-SESS": "DESKAUD", "AUD-SIG-TF4H": "DESKAUD", "MEC-TFWKND-GAP": "DESKAUD", "TRT-TFSESS": "TRAIT"}


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def decide() -> dict:
    V, dec, an, seg_rules = {}, {}, {}, {}
    for hid, (f, key) in TWO_SEG.items():
        r = C.load(f)
        sr = {s: r["segments"][s]["rule"] for s in ("IS", "HO")}
        va, vb, ov = ST.two_part(sr["IS"]["pass"], sr["IS"]["fail"], sr["HO"]["pass"], sr["HO"]["fail"])
        V[hid] = {"A": va, "B": vb, "overall": ov}
        dec[hid] = max((sr[s]["holm"].get(key) if sr[s]["holm"].get(key) is not None else 1.0) for s in ("IS", "HO"))
        an[hid] = max((sr[s]["holm_an"].get(key) if sr[s]["holm_an"].get(key) is not None else 1.0) for s in ("IS", "HO"))
        seg_rules[hid] = sr
    t = C.load("res_trt.json")
    p = t["primary"]
    v = "supports" if p["pass"] else ("contradicts" if p["contra"] else "inconclusive")
    V["TRT-TFSESS"] = {"A": v, "B": v, "overall": v}
    dec["TRT-TFSESS"] = p.get("p_perm") if p.get("p_perm") is not None else 1.0
    an["TRT-TFSESS"] = p.get("p_fisher") if p.get("p_fisher") is not None else 1.0
    return {"verdicts": V, "decisive": dec, "analytic": an, "segment_rules": seg_rules,
            "programme_holm": ST.holm(dec), "programme_holm_analytic": ST.holm(an)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fams = {h: family_of(FAMILY[h], root=root) for h in IDS}
    n = {f: n_trials(f, root=root) for f in set(fams.values())}
    n["PROGRAM"] = n_trials("PROGRAM", root=root)
    D["families"], D["n_trials"] = fams, n
    D["sidak"] = {h: {"family": ST.sidak(p, n[fams[h]]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": ST.sidak(p, n[fams[h]]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    void = bool(pr["proxy"].get("is_void_flag"))
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"],
              "programme_holm": V["programme_holm"], "programme_holm_analytic": V["programme_holm_analytic"]}
    rows = [C.record("D-SESSIG-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "power": {k: v for k, v in pr["power"].items() if k != "checks"}, "proxy": {k: v for k, v in pr["proxy"].items() if k != "checks"},
                      "tfrisk_cash_ratio": pr["comparator"]["stock_etf_cash_ratio"], "factors_sha256": pr["comparator"]["factors_file"]["sha256"]},
                     note="SESSIG step 0: premise checks pass (house 1h / in-force 4h sigma reproduced; TFRISK session ratios rebuilt exactly; "
                          "4h aggregation exact; first passage synthetic); descriptive")]
    for hid, (f, key) in TWO_SEG.items():
        r = C.load(f)
        v = V["verdicts"][hid]
        for s, segname, verdict in (("IS", "llm_in_sample", v["A"]), ("HO", "clean_holdout", v["B"])):
            arms = {k: ({kk: vv for kk, vv in x.items() if kk != "boot"} if isinstance(x, dict) else x) for k, x in r["segments"][s].items() if k != "rule"}
            m = {**common, "family": FAMILY[hid], "family_ledger": V["families"][hid], "overall": v["overall"], "segment_verdict": verdict,
                 "decisive_p": V["decisive"][hid], "sidak": V["sidak"][hid], "analytic": V["analytic_sidak"][hid],
                 "segment_rule": V["segment_rules"][hid][s], "arms": arms,
                 "void_flag": bool(void and s == "IS" and hid in ("AUD-TFSTOP-HIT", "AUD-TFSTOP-SESS"))}
            rows.append(C.record(hid, segname, verdict, m, note=f"SESSIG {hid} {segname}: {verdict} (overall {v['overall']})"))
    t = C.load("res_trt.json")
    v = V["verdicts"]["TRT-TFSESS"]
    m = {**common, "family": "TRAIT", "family_ledger": V["families"]["TRT-TFSESS"], "overall": v["overall"], "decisive_p": V["decisive"]["TRT-TFSESS"],
         "sidak": V["sidak"]["TRT-TFSESS"], "analytic": V["analytic_sidak"]["TRT-TFSESS"], "primary": t["primary"], "weekend": t["weekend"],
         "is_ho": t["is_ho"], "A": t["A"], "B": t["B"], "spread_B_sd_L": t["spread_B_sd_L"],
         "segment_note": "clean_holdout only (post-cutoff, one regime); Part A 2026-11-05 .. 12-01 / Part B 12-02 .. 12-28, internal split"}
    rows.append(C.record("TRT-TFSESS", "clean_holdout", v["overall"], m, note=f"SESSIG TRT-TFSESS: {v['overall']}"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:6000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
