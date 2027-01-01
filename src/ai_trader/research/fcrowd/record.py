"""FCROWD record step (bookkeeping, added after the registration; the registered statistic is run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcrowd.record '{"premise": "...", ...}'

Three rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-FCROWD-P pooled
(descriptive) and OVL-FCROWD-EXIT-WS16 llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/fcrowd/res.json; data/research/fcrowd/premise.json; data/research/fcrowd/premise_a.json; data/research/fcrowd/premise_nulls.json; "
        "research/reports/fcrowd_2027-01-01.md")
KEYS = ("D", "t", "hi", "lo", "p_hi", "p_lo", "pass", "contra", "n", "blocks", "fired", "meanR_signal", "meanR_card")


def main(commits: dict) -> list[dict]:
    pr, pa, r = C.load("premise.json"), C.load("premise_a.json"), C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    rows = [C.record("D-FCROWD-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"], "check_detail": pr["checks"],
        "rb1_edge20": pa["rb1_edge20"], "rb1_cards": {"three": pa["rb1_cards"]["three"], "all_open_cards": {k: v for k, v in pa["rb1_cards"]["all_open_cards"].items() if k != "mismatch"}},
        "rb1_replica": pa["rb1_replica"], "counts": pa["counts"], "ho_open": pa["ho_open"], "thresholds": {e: pa["null"][e]["design_t"] for e in C.SEGS},
        "flip_false_rates_placebo": {e: pa["null"][e]["flip_0.05_placebo"] for e in C.SEGS}, "power": pr["power"], "ip1": pr["ip1"]},
        note=("FCROWD premise outputs (descriptive): RB-1 exact on EDGE20's stream and thresholds, on the card's P_funding for three stored cards and 1,453 / 1,453 "
              "stored open cards, and the history replica vs the frozen code; the card's window is the last 200 prints (66.3 d at 8 h, 33.2 d at 4 h), not 90 d; "
              "the point fires on 71 / 71 / 78 / 77 % of spec A trades (median 4-12 h after entry); the ideation's label-swap test false-contras 13-25 % on "
              "placebo worlds -> studentized t thresholds; power about 0 -> later read OVL-FCROWD-EXIT-WS16-L."),
        data=DATA, registry=reg)]
    M, vd = r["multiplicity"], r["verdict"]
    cells, comp, parts, arms = r["cells"], r["companions"], r["parts"], r["arms"]
    note = ("Card funding-crowding exit (P_funding fires on the trade's side, the rule as coded) vs the signal exit, identical entries, funding paid in both: D "
            + " / ".join(f"{cells[e]['D']:+.3f} (t {cells[e]['t']:+.2f})" for e in C.SEGS) + " R per trade (E1 / E2 / E3 / HO); negative everywhere, no era beyond "
            "its calibrated lo -> inconclusive / inconclusive. The exit fires on " + " / ".join(str(cells[e]["fired"]) for e in C.SEGS) + " trades; fired winners lose "
            + " / ".join(f"{parts[e]['mean_d_fired_winners']:+.1f}" for e in C.SEGS) + " R each, fired losers gain " + " / ".join(f"{parts[e]['mean_d_fired_losers']:+.2f}" for e in C.SEGS)
            + " R each; winners keep " + " / ".join(f"{100 * parts[e]['winner_R_kept_share']:.0f}" for e in C.SEGS) + " % of their R. Longs " + " / ".join(f"{comp[e]['longs']['mean_d']:+.2f}" for e in C.SEGS)
            + ", shorts " + " / ".join(f"{comp[e]['shorts']['mean_d']:+.2f}" for e in C.SEGS) + " (post hoc split, no weight). Arms: tighten to 2 sigma "
            + " / ".join(f"{arms[e]['tighten_2sigma']['D']:+.2f}" for e in C.SEGS) + "; core reversal verdict " + " / ".join(f"{arms[e]['core_reversal_verdict']['D']:+.2f}" for e in C.SEGS)
            + ". The ideation's label-swap test (miscalibrated) does not contradict either.")
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        es = C.IS if key == "IS" else ("HO",)
        fam = M["ledger_family"]
        extra = {"companions": {e: comp[e] for e in es}, "parts": {e: parts[e] for e in es}, "arms": {e: arms[e] for e in es}}
        if key == "HO":
            extra["ho_with_open"] = r["ho_with_open"]
        rows.append(C.record("OVL-FCROWD-EXIT-WS16", seg, vd[seg], {
            **base, "kind": "overlay", "prior": C.PRIOR["OVL-FCROWD-EXIT-WS16"], "family": "TRISK", "ledger_family": fam, "n_trials": M["n_trials"],
            "decisive_p_hi": M["p_decisive_hi"], "decisive_p_lo": M["p_decisive_lo"], "sidak_hi": M["sidak_hi"], "sidak_lo_min": M["sidak_lo_min"],
            "segment_verdicts": vd, "cells": {e: {k: cells[e].get(k) for k in KEYS} for e in es}, "tier3a": bool(r["tier3a"]), "tier3a_eligible": True, **extra},
            note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
