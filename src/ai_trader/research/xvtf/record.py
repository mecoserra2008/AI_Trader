"""XVTF verdicts and result rows (research/hypotheses_pending/XVTF.yaml).

Rules (registered):
- REP-WICK-TF-X (primary): a part passes iff its gate holds (>= 30 units with a fresh truth on >= 3 days), the symbol-day
  cluster bootstrap lb95 of the local share > 0.6, the share >= 0.7 and the part's bootstrap p < 0.05; it fails iff the
  gate holds and ub95 < 0.6. Decisive p = the larger of the two parts' p.
- REP-RV4-TF-X (the only active secondary; Holm over the active secondaries = its raw p): a part passes iff its gate holds
  (>= 30 spikes on >= 3 days on the registered pairs), lb95 of the mean clipped closure > 0.5, the mean >= 0.6 and the
  Holm-adjusted p < 0.05; it fails iff the gate holds and ub95 < 0.5.
- Two-part ids: Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
  contradicts iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive.
- MEC-XT-LEAD: void by the premise (no external quote at 2 s or finer on disk): run false, inconclusive.
- Harsh readings: Sidak at ledger.n_trials(<family>) and ('PROGRAM') from origin's ledger (XVTF_LEDGER_ROOT), on the
  decisive p and on the analytic companion p; Holm over both active ids beside.
One clean_holdout row per hypothesis id (parts in metrics); one pooled descriptive row for D-XVTF-0. The later reads
(-L) get no row now.

    XVTF_LEDGER_ROOT=<origin copy> XVTF_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 \\
        .venv/Scripts/python.exe -m ai_trader.research.xvtf.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import common as C

PRIMARY = "REP-WICK-TF-X"
SECONDARY = ("REP-RV4-TF-X",)
VOID = "MEC-XT-LEAD"
FAMILY = {"REP-WICK-TF-X": "DESKAUD", "REP-RV4-TF-X": "xt_gap", "MEC-XT-LEAD": "xt_leadlag"}
ORIG = {"REP-WICK-TF-X": "H-MEC-WICK (supports): crypto last-only stop crossings safe at +1h 32.5 / 26.2 points more often than both-cross (Parts A / B); settings.yaml:16 stop_trigger_by MarkPrice",
        "REP-RV4-TF-X": "H-RV4 (supports): perp-spot basis spikes close 0.85 / 0.88 (median over 20 pairs, 3 s); H-REP-RV4-XV 0.82 / 0.86 on 177 Bybit-Binance pairs (5m)",
        "MEC-XT-LEAD": "OILMM: no 1 m lead between WTI (cTrader m1) and CLUSDT; CLUSDT led the Pyth CME feed by 0.5-1 s on ticks"}
PREMISE = ("comparator", "cadence", "overlap", "units", "pilot", "sanity", "pit")


def decide() -> dict:
    wk, rv = C.load("res_wick.json"), C.load("res_rv4.json")
    dec = {PRIMARY: wk["decisive"], "REP-RV4-TF-X": rv["decisive"]}
    an = {PRIMARY: wk["decisive_analytic"], "REP-RV4-TF-X": rv["decisive_analytic"]}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    hp_an = C.holm({h: an[h] for h in SECONDARY})
    V = {}
    a, b = wk["parts"]["A"], wk["parts"]["B"]
    V[PRIMARY] = dict(zip(("A", "B", "overall"), C.two_seg(a["pass"] and a["p"] < 0.05, a["fail"], b["pass"] and b["p"] < 0.05, b["fail"]), strict=True))
    g = hp["REP-RV4-TF-X"] is not None and hp["REP-RV4-TF-X"] < 0.05
    a, b = rv["parts"]["A"], rv["parts"]["B"]
    V["REP-RV4-TF-X"] = dict(zip(("A", "B", "overall"), C.two_seg(a["pass"] and g, a["fail"], b["pass"] and g, b["fail"]), strict=True))
    return {"verdicts": V, "decisive": dec, "analytic": an, "holm_secondaries": hp, "holm_secondaries_analytic": hp_an,
            "holm_programme_both": C.holm(dec)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    env = os.environ.get("XVTF_LEDGER_ROOT")
    root = Path(env) if env else None
    fams = {h: family_of(FAMILY[h], root=root) for h in (PRIMARY, *SECONDARY)}
    n = {f: n_trials(f, root=root) for f in set(fams.values())}
    n["PROGRAM"] = n_trials("PROGRAM", root=root)
    D["family"] = fams
    D["n_trials"] = n
    D["sidak"] = {h: {"family": C.sidak(p, n[fams[h]]), "program": C.sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, n[fams[h]]), "program": C.sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    from . import run as R

    R.registry()                                   # in-memory registry patch (XVTF_REGISTRY)
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"],
              "holm_secondaries": V["holm_secondaries"], "holm_secondaries_analytic": V["holm_secondaries_analytic"],
              "holm_programme_both": V["holm_programme_both"],
              "segment_note": "clean_holdout only (post-cutoff, one November week pair); internal split week 1 / week 2, not an LLM-cutoff holdout"}
    rows = [C.record("D-XVTF-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "xt_live_ctrader": {"quotes_sampled_rows": pr["cadence"]["quotes_sampled"]["rows"], "weekdays": pr["cadence"]["quotes_sampled"]["weekdays"],
                                          "fix_ticks": pr["cadence"]["ctrader_fix_dir_exists"], "session_quotes": pr["cadence"]["session_quotes_total"]},
                      "truth": pr["overlap"]["truth"], "joint_minutes": {p: v["joint_minutes"] for p, v in pr["overlap"]["pairs"].items()},
                      "scale_median_b_bp": {p: v["scale_median_b_bp"] for p, v in pr["overlap"]["pairs"].items()},
                      "k_scan_units": pr["units"]["wick"]["k_scan_units"], "k_registered": pr["units"]["wick"]["k_registered"],
                      "rv4_units": pr["units"]["rv4"]["registered_pairs"]["total"], "pilot": pr["pilot"]["placebo"]},
                     note="XVTF step 0: premise checks pass; xt/live holds no session-hour cTrader quote (6 Saturday polls), so the replications use the XT pilot's m1 bars against flow_1m; MEC-XT-LEAD void; descriptive")]
    res = {PRIMARY: C.load("res_wick.json"), "REP-RV4-TF-X": C.load("res_rv4.json")}
    for h in (PRIMARY, *SECONDARY):
        v = V["verdicts"][h]
        r = res[h]
        m = {**common, "source_numbers": ORIG[h], "family": FAMILY[h], "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "holm_p": V["holm_secondaries"].get(h) if h != PRIMARY else V["decisive"][h],
             "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "part_A": r["parts"]["A"], "part_B": r["parts"]["B"]}
        if h == PRIMARY:
            m["descriptive"] = r["descriptive"]
        else:
            m["descriptive_CLUSDT"] = r["descriptive_CLUSDT"]
            m["dropped_no_b_at_plus60"] = r["dropped_no_b_at_plus60"]
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"XVTF {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    rows.append(C.record(VOID, "clean_holdout", "inconclusive",
                         {**common, "run": False, "void": True, "family": FAMILY[VOID], "source_numbers": ORIG[VOID],
                          "reason": "D-XVTF-P: no external quote at 2 s or finer on disk (xt/live: 6 Saturday polls, no FIX ticks; the only session-hour quote is 60 s m1 bars)",
                          "reopen": "a new id on cTrader FIX QUOTE ticks if the user restarts the recorder (data gap 3)"},
                         note="XVTF MEC-XT-LEAD: void by the premise (cadence 60 s > 2 s); not run"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:4000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["verdict"])
