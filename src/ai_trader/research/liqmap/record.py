"""LIQMAP verdicts and result rows (research/hypotheses_pending/LIQMAP.yaml).

Rules (registered):
- H-AUD-LQMAP-CAL (primary, raw): a part passes iff the day-bootstrap ub95 of the median log ratio < ln 0.25; fails iff
  lb95 > ln 0.25.
- Secondaries (Holm over their decisive p): H-AUD-LQ3-DECAY (one pooled statistic: passes iff ub95(T) < 0 and mean d(young)
  > 0; fails iff lb95(T) > 0), H-AUD-LQMAP-NET (passes iff lb95 of the mean gain > 0 and the mean gain >= 0.10; fails iff
  ub95 < 0.10), H-MEC-LQ-OIDROP (passes iff ub95 of the median share < 0.10; fails iff lb95 > 0.10). Decisive p = the larger
  of the two parts' bootstrap p (DECAY: its one p). A secondary supports only if it passes AND its Holm-adjusted p < 0.05.
- Two-part ids: Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
  contradicts iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive.
- Harsh readings: Sidak at ledger.n_trials('FORECAST') and ('PROGRAM') from origin's ledger (LIQMAP_LEDGER_ROOT), on the
  decisive p (bootstrap floor 1 / 2001) and on the analytic companion (not floored).
One clean_holdout row per hypothesis id (parts in metrics); one pooled row per D-id (descriptive; verdict inconclusive as the
placeholder, the outcome in metrics.result / bug / rate).

    LIQMAP_LEDGER_ROOT=<origin copy> LIQMAP_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 \\
        .venv/Scripts/python.exe -m ai_trader.research.liqmap.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import common as C

PRIMARY = "H-AUD-LQMAP-CAL"
SECONDARY = ("H-AUD-LQ3-DECAY", "H-AUD-LQMAP-NET", "H-MEC-LQ-OIDROP")
DIDS = ("D-LQM-1", "D-LQM-2", "D-LQM-3", "D-LQ-SIDE", "D-LQ-CARD")
FAMILY = "DESKAUD"
ORIG = {"H-AUD-LQMAP-CAL": "H-REP-LQ4F: hours into a printed bin record about 2x the liquidation USD of matched hours (location); magnitude never audited",
        "H-AUD-LQ3-DECAY": "H-REP-LQ4F's d +0.79 (location value of the printed map); the LQ3 map has been frozen since 2026-12-09 (D-LQ3-1)",
        "H-AUD-LQMAP-NET": "geometry.py:217 skips OI decreases (the map says itself that it overstates)",
        "H-MEC-LQ-OIDROP": "none (mechanical); the netting rate a netted map would use"}


def seg_rules() -> dict:
    c, n, d, o = C.load("res_cal.json"), C.load("res_net.json"), C.load("res_decay.json"), C.load("res_oidrop.json")
    an = lambda r: (r.get("analytic") or {}).get("p")  # noqa: E731
    two = lambda r: {"A": r["A"], "B": r["B"], "p": max(r["A"]["p"], r["B"]["p"]),  # noqa: E731
                     "p_an": max(an(r["A"]) if an(r["A"]) is not None else 1.0, an(r["B"]) if an(r["B"]) is not None else 1.0)}
    return {"H-AUD-LQMAP-CAL": two(c), "H-AUD-LQMAP-NET": two(n), "H-MEC-LQ-OIDROP": two(o),
            "H-AUD-LQ3-DECAY": {"T": d["pooled"], "p": d["pooled"]["p"], "p_an": an(d["pooled"]) if an(d["pooled"]) is not None else 1.0}}


def decide() -> dict:
    sr = seg_rules()
    dec = {h: v["p"] for h, v in sr.items()}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    hp_an = C.holm({h: sr[h]["p_an"] for h in SECONDARY})
    hp_all = C.holm(dec)
    V = {}
    for h, v in sr.items():
        g = True if h == PRIMARY else (hp[h] is not None and hp[h] < 0.05)
        if "T" in v:
            t = v["T"]
            ov = "supports" if (t["pass"] and g) else "contradicts" if t["fail"] else "inconclusive"
            V[h] = {"A": None, "B": None, "overall": ov}
        else:
            va, vb, ov = C.two_seg(v["A"]["pass"] and g, v["A"]["fail"], v["B"]["pass"] and g, v["B"]["fail"])
            V[h] = {"A": va, "B": vb, "overall": ov}
    return {"segments": sr, "decisive": dec, "analytic": {h: v["p_an"] for h, v in sr.items()}, "holm_secondaries": hp,
            "holm_secondaries_analytic": hp_an, "holm_programme_all4": hp_all, "verdicts": V}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    env = os.environ.get("LIQMAP_LEDGER_ROOT")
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
    from . import run as R

    R.registry()                                   # in-memory registry patch (LIQMAP_REGISTRY)
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in ("comparator", "repro_lq4f", "repro_liqgate", "coverage", "units", "pit", "sanity")}
    dc = C.load("res_dchecks.json")
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "holm_secondaries": V["holm_secondaries"],
              "holm_secondaries_analytic": V["holm_secondaries_analytic"], "holm_programme_all4": V["holm_programme_all4"]}
    rows = [C.record("D-LIQMAP-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "replay": pr["comparator"]["replay"], "lq2_cache_oi_convention": pr["comparator"]["lq2_cache_oi_convention"],
                      "repro_lq4f": pr["repro_lq4f"]["reproduced"], "repro_liqgate": pr["repro_liqgate"]["per_part"], "units": pr["units"]["units"]},
                     note=(f"LIQMAP step 0: every premise check passes (comparator replay {pr['comparator']['replay']['exact']:,} / "
                           f"{pr['comparator']['replay']['pairs']:,}, REP-LQ4F and LIQGATE counts reproduced, coverage, units, PIT, sanity); descriptive"))]
    for k in DIDS:
        r = dc[k]
        rows.append(C.record(k, "pooled", "inconclusive", {**common, "descriptive": True, "result": r["result"], "bug": r["bug"], "rate": r.get("rate"),
                                                          "detail": {x: y for x, y in r.items() if x not in ("result", "bug", "rate")}},
                             note=f"LIQMAP {k}: {r['result']} (rate {r.get('rate')}); exact check, descriptive"))
    for h in (PRIMARY, *SECONDARY):
        v = V["verdicts"][h]
        s = V["segments"][h]
        m = {**common, "source_numbers": ORIG[h], "family": FAMILY, "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "holm_p": V["holm_secondaries"].get(h), "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "segment_note": "clean_holdout only (post-cutoff, one Nov-Dec regime); internal split, not an LLM-cutoff holdout"}
        if "T" in s:
            m["pooled"] = s["T"]
            dd = C.load("res_decay.json")
            m["per_map"] = {p: dd[p] for p in ("A", "B")}
            m["by_age"] = dd["by_age_descriptive"]
        else:
            m["part_A"], m["part_B"] = s["A"], s["B"]
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"LIQMAP {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1)[:6000])
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
