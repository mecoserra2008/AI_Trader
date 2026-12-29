"""SENTAUD verdicts and result rows (research/hypotheses_pending/SENTAUD.yaml).

Rules (registered):
- H-AUD-SENT-CLOCK (primary, alone at 5 %): a part passes iff its gate holds (>= 40 known rising events on >= 5 days) and
  the day-bootstrap TOST p < 0.05 (the 5th-95th percentile band of d inside (-0.10, +0.10)); it fails iff lb95 > 0.10 or
  ub95 < -0.10.
- H-AUD-TONE-LLM (secondary, alone at 5 %; it has no Holm partner): a part passes iff its gate holds (>= 50 headlines where
  both labels are non-neutral, on >= 4 days), ub95 of the sign kappa < 0.40 and the point kappa < 0.30; it fails iff
  lb95 >= 0.40. Void (inconclusive, run false) if fewer than 300 headlines are matched.
- Two-part ids: Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
  contradicts iff B fails; overall supports iff both, contradicts iff either, else inconclusive.
- Decisive p = the larger of the two parts' bootstrap p (floor 1 / 2001). Harsh readings (reported, not the verdict): Holm
  over the two decisive p; Sidak at ledger.n_trials(family) and ('PROGRAM') from origin's ledger (SENTAUD_LEDGER_ROOT),
  on the decisive p and on the analytic companion p.
One clean_holdout row per hypothesis id (parts in metrics); one pooled descriptive row for D-SENTAUD-0.

    SENTAUD_LEDGER_ROOT=<origin copy> SENTAUD_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 \\
        .venv/Scripts/python.exe -m ai_trader.research.sentaud.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import common as C

PRIMARY = "H-AUD-SENT-CLOCK"
SECONDARY = "H-AUD-TONE-LLM"
FAMILY = "SENT"
PREMISE = ("comparator", "replay", "units", "pilot", "sanity", "pit")
ORIG = {PRIMARY: "desk/sentiment.py:46, :236-263: rising iff z = (mean x_last6h - mean x_base) / sd(x_base) >= 1, x = ln(1 + mentions / h), base = up to 168 h of all hours",
        SECONDARY: "desk/text.py:14-92 lexicon tone (|tone| < 0.05 neutral) printed per item in news.md and as z_tone in sentiment.md; the challenge card uses SENT LLM tuples instead"}


def _two(r: dict) -> dict:
    a, b = r["parts"]["A"], r["parts"]["B"]
    return dict(zip(("A", "B", "overall"), C.two_seg(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))


def _maxp(r: dict, key: str):
    v = [r["parts"][p].get(key) for p in C.PARTS]
    return None if any(x is None for x in v) else max(v)


def decide() -> dict:
    ck, tn = C.load("res_clock.json"), C.load("res_tone.json")
    V = {PRIMARY: _two(ck), SECONDARY: _two(tn)}
    if tn.get("void"):
        V[SECONDARY] = {"A": "inconclusive", "B": "inconclusive", "overall": "inconclusive"}
    dec = {PRIMARY: _maxp(ck, "p_tost_boot"), SECONDARY: _maxp(tn, "p_boot")}
    an = {PRIMARY: _maxp(ck, "p_tost_analytic"), SECONDARY: _maxp(tn, "p_analytic")}
    return {"verdicts": V, "decisive": dec, "analytic": an, "holm_block": C.holm(dec), "holm_block_analytic": C.holm(an), "tone_void": bool(tn.get("void"))}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    env = os.environ.get("SENTAUD_LEDGER_ROOT")
    root = Path(env) if env else None
    fam = family_of(FAMILY, root=root)
    n_f, n_p = n_trials(fam, root=root), n_trials("PROGRAM", root=root)
    D["family"] = fam
    D["n_trials"] = {fam: n_f, "PROGRAM": n_p}
    D["sidak"] = {h: {"family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "holm_block": V["holm_block"],
              "holm_block_analytic": V["holm_block_analytic"]}
    u = pr["units"]
    rows = [C.record("D-SENTAUD-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "replay": {k: pr["replay"][k] for k in ("snapshots", "rows", "label_agreement", "all_fields_agreement", "evidence_share")},
                      "units_clock": u["clock"], "units_tone": {k: u["tone"][k] for k in ("matched", "split_day", "both_nonneutral", "both_nonneutral_parts", "kappa_max_3class")},
                      "pilot": {"clock_sd": {p: pr["pilot"]["clock"][p]["sd_median"] for p in C.PARTS},
                                "tone_se0": {p: pr["pilot"]["tone"][p]["se0"] for p in C.PARTS}}},
                     note="SENTAUD step 0: every premise check passes (constants and lines, trend unchanged since 353079d, stored tone = text.tone, "
                          "label replay 44,940 / 44,940, PIT, metric sanity); descriptive")]
    res = {PRIMARY: C.load("res_clock.json"), SECONDARY: C.load("res_tone.json")}
    for h in (PRIMARY, SECONDARY):
        v = V["verdicts"][h]
        r = res[h]
        m = {**common, "source_numbers": ORIG[h], "family": FAMILY, "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "part_A": r["parts"]["A"], "part_B": r["parts"]["B"], "desc": r.get("desc"),
             "segment_note": "clean_holdout only (post-cutoff, one Nov-Dec regime); internal split, not an LLM-cutoff holdout"}
        if h == PRIMARY:
            m["falling_arm"] = r.get("falling_arm")
        else:
            m.update({"split_day": r.get("split_day"), "n_matched": r.get("n"), "n_both_nonneutral": r.get("n_both_nonneutral"), "void": r.get("void")})
            if r.get("void"):
                m["run"] = False
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"SENTAUD {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:4000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["verdict"])
