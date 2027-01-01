"""EDGE20 record step (bookkeeping, added after the registration; the registered statistics are run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge20.record '{"premise": "...", ...}'

Six rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-EDGE20-P and
D-CLUSBLOCK pooled (descriptive), OVL-TSTOP72-WS16 and OVL-CLUSCAP-WS16 llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/edge20/res.json; data/research/edge20/premise.json; data/research/edge20/premise_a.json; data/research/edge20/premise_b.json; "
        "data/research/edge20/premise_nulls_a.json; data/research/edge20/premise_nulls_b.json; research/reports/edge20_2027-01-01.md")
KEYS = ("D", "t", "hi", "lo", "p_hi", "p_lo", "pass", "contra", "n", "blocks", "meanR_signal", "meanR_72h", "fired", "S_lab", "S_clus", "n_lab", "n_clus", "days")


def _k(c: dict) -> dict:
    return {k: c.get(k) for k in KEYS if k in c}


def main(commits: dict) -> list[dict]:
    pr, pa, pb = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json")
    r = C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    M = r["multiplicity"]
    rows = [C.record("D-EDGE20-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"], "check_detail": pr["checks"],
        "rb1_tstop": pa["rb1_tstop"], "rb1_edge19": pa["rb1_edge19"], "rb1_r72": pa["rb1_r72"], "ts_counts": pa["counts"], "ts_null": pa["null"],
        "ts_power": pa["power"], "cc_null": pb["null"], "cc_design_t": pb["design_t"], "cc_power": pb["power"], "registered": pr["registered"]},
        note=("EDGE20 premise outputs (descriptive): RB-1 exact on TSTOP's bn cells, EDGE19's stop cells and spec A's signal-exit trades (Stepper = "
              "trend_sleeves.walk); the 72 h stop fires on 66-69 % of closed trades; the ideation's block label-swap rule is miscalibrated on real noise "
              "(false 10.6-20.2 %; CLUSCAP placebo 7.4-10.4 % in E3), a studentized bootstrap too (E3 12 %); registered: design-null thresholds on the "
              "studentized t; powers low (TSTOP72 contra at -0.10 R 0-0.07; CLUSCAP 0.04-0.13) -> both -L later reads."),
        data=DATA, registry=reg)]
    cb = r["clusblock"]
    rows.append(C.record("D-CLUSBLOCK", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "counts": cb, "admitted_hash": r["cluscap"]["admitted_hash"]},
        note=("Outcome-free entry counts of spec A's 3-slot first-come book on Binance universe L (one open position per same-bet class): refused by the "
              "clause, sector / clusters 'lab': E1 294 / 276, E2 148 / 139, E3 274 / 218, HO 16 / 21 of 560 / 469 / 790 / 137 candidates. On the no-clause "
              "book's state the sector clause would refuse 93 / 60 / 101 / 19 entries and the clusters 82 / 52 / 78 / 14, nearly all shared (cluster-only "
              "1 / 7 / 1 / 1); path dependence makes the admitted sets differ by 29 / 35 / 54 / 16 (sector only) and 28 / 44 / 57 / 10 (cluster only). "
              "btc_beta dominates both clauses on universe L."),
        data=DATA, registry=reg))
    ts, cc = r["tstop72"], r["cluscap"]

    def fts(e):
        c, p = ts["cells"][e], ts["parts"][e]
        return (f"{e} D {c['D']:+.3f} R (signal {c['meanR_signal']:+.3f} -> 72 h {c['meanR_72h']:+.3f}; t {c['t']:+.2f} vs lo {c['lo']:.2f}; winners keep "
                f"{p['winner_R_kept_share']:.2f} of their R, losers gain {p['mean_d_losers']:+.2f} R each; {c['n']} trades, {c['fired']} cut)")

    note_ts = ("Spec A on Binance 4h (k 4.0, identical entries), 72 h time stop vs signal exit: " + "; ".join(fts(e) for e in C.SEGS)
               + ". The time stop costs R in every era but the cost sits in a few large winners, so no era passes the calibrated reading. Companions: the "
                 "ideation's label-swap test inconclusive everywhere; the bootstrap-t (miscalibrated) contradicts in E2 only. Post hoc 1,200 h backstop "
                 "(labelled): D " + " / ".join(f"{ts['arms'][e]['1200']['D']:+.3f}" for e in C.SEGS) + ". Winner side seen (TSTOP).")

    def fcc(e):
        c = cc["cells"][e]
        return f"{e} D {c['D']:+.4f} R/day (S_lab {c['S_lab']:+.4f} -> S_clus {c['S_clus']:+.4f}; t {c['t']:+.2f}; trades {c['n_lab']} / {c['n_clus']})"

    note_cc = ("Spec A's 3-slot book, one open position per class, clusters ('lab') vs sector labels, btc_beta unchanged: " + "; ".join(fcc(e) for e in C.SEGS)
               + ". IS: E2 and E3 negative, neither beyond the calibrated lo -> inconclusive; HO inconclusive. The clusters' own trades earned less than "
                 "the labels' own trades in E1-E3 (" + " / ".join(f"{cc['desc'][e]['own_trades']['clus_only_meanR']:+.2f} vs {cc['desc'][e]['own_trades']['sector_only_meanR']:+.2f}"
                                                              for e in ("E1", "E2", "E3")) + " R). 'all' partition arm similar.")
    for hid, res, note, is_eras in (("OVL-TSTOP72-WS16", ts, note_ts, C.TS_IS), ("OVL-CLUSCAP-WS16", cc, note_cc, C.CC_IS)):
        vd = res["verdict"]
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            cells = {e: _k(res["cells"][e]) for e in is_eras} if key == "IS" else {"HO": _k(res["cells"]["HO"])}
            extra = {"parts": {e: res["parts"][e] for e in (is_eras if key == "IS" else ("HO",))}, "arms": res["arms"], "ho_with_open": res["ho_with_open"],
                     "winner_side_seen": True} if hid == "OVL-TSTOP72-WS16" else {"desc": res["desc"], "arms": res["arms"], "e1_descriptive": _k(res["cells"]["E1"])}
            rows.append(C.record(hid, seg, vd[seg], {
                **base, "kind": "overlay", "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "ledger_family": M["ledger_family"],
                "n_trials": M["n_trials"], "decisive_p_hi": M["p_decisive_hi"][hid], "decisive_p_lo": M["p_decisive_lo"][hid], "holm_hi": M["holm_hi"][hid],
                "holm_lo": M["holm_lo"][hid], "sidak_hi": M["sidak_hi"][hid], "sidak_lo": M["sidak_lo"][hid], "segment_verdicts": vd, "cells": cells,
                "companions": {e: res["companions"][e] for e in (is_eras if key == "IS" else ("HO",))}, "premise_power": pr["power"]["tstop72" if hid == "OVL-TSTOP72-WS16" else "cluscap"],
                "reading": "design-null thresholds on the studentized t (premise amendment 1)", "tier3a": False, "tier3a_eligible": True, **extra},
                note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
