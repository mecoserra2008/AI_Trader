"""EDGE19 record step (bookkeeping, added after the registration; the registered statistics are run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge19.record '{"premise": "...", ...}'

Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-VENUE-P pooled
(descriptive), OVL-VENUE-SWITCH and OVL-STOP44-WS16 llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/edge19/res.json; data/research/edge19/premise.json; data/research/edge19/premise_v.json; data/research/edge19/premise_s.json; "
        "data/research/edge19/premise_s2.json; research/reports/edge19_2026-12-30.md")
VK = ("S", "lb90", "ub90", "lb90_t", "ub90_t", "months", "days", "p_boot", "pass", "contra")
SK = ("D", "p_hi", "p_lo", "null_sd", "blocks", "n0", "n1", "meanR0", "meanR1", "pass", "contra")


def _k(c: dict, keys) -> dict:
    return {k: c.get(k) for k in keys if k in c}


def main(commits: dict) -> list[dict]:
    pr, pv, ps, ps2 = C.load("premise.json"), C.load("premise_v.json"), C.load("premise_s.json"), C.load("premise_s2.json")
    r = C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    M = r["multiplicity"]
    rows = [C.record("D-VENUE-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"], "check_detail": pr["checks"],
        "rb1_venue": pv["rb1"], "rb1_stop": ps["rb1"], "venue_counts": {s: {k: v for k, v in c.items() if k != "cme_months_list"} for s, c in pv["counts"].items()},
        "venue_null": pv["null"], "venue_power": pv["power"], "stop_counts": ps["counts"], "stop_bootstrap_null": ps["null"],
        "stop_var_ratio": ps2["var_ratio_to_30d"], "stop_flip_null": ps2["null"], "stop_power": ps2["power"], "registered": pr["registered"]},
        note=("EDGE19 premise outputs (descriptive): RB-1 exact on FUTCARRY's carry table and STOPBN's caps / truth; venue rule on CME 13 / 1 / 0 / 0 months; "
              "random switch dates on a zero differential cost -0.92 / -0.16 %/yr; timing null E1 46.5 %, joint 0; stop arms share every IS entry; percentile "
              "bootstrap false pass 5.8-8.8 % -> randomisation test at 30-day blocks (3.4-6.4 %); powers 0.12 / 0.11 / HO 0 (venue), 0.22 / 0.14 / 0.18 / HO 0.06 "
              "(stop). Disclosed: the premise cell zero_diff_rule_states made the venue rule's IS saving derivable."),
        data=DATA, registry=reg)]
    v = r["venue"]
    vc = v["cells"]

    def fv(e):
        c = vc[e]
        return f"{100 * c['S']:+.2f} %/yr (boot [{100 * c['lb90']:+.2f}, {100 * c['ub90']:+.2f}], CR1 t [{100 * c['lb90_t']:+.2f}, {100 * c['ub90_t']:+.2f}]; {c['months']} months)"

    a = v["arms"]
    note_v = (f"Net saving vs always-perp (CME iff trailing 30-day funding - basis > 10 %/yr, monthly; 10.5 bp per switch, 6 bp per roll on CME): "
              f"E1 {fv('E1')}; E2 {fv('E2')}; GAP 0 and HO 0 (no CME month). IS: E1 passes, E2 does not (one CME month, 2024-04) -> inconclusive; the IS "
              f"reading was SEEN through a disclosed premise cell. Arms E1 / E2: CME leg 6 bp {100 * a['cme_leg_6bp']['E1']['S']:+.2f} / "
              f"{100 * a['cme_leg_6bp']['E2']['S']:+.2f}; thr 5 % {100 * a['thr_5pct']['E1']['S']:+.2f} / {100 * a['thr_5pct']['E2']['S']:+.2f}; thr 15 % "
              f"{100 * a['thr_15pct']['E1']['S']:+.2f} / {100 * a['thr_15pct']['E2']['S']:+.2f}; always-CME {100 * a['always_cme']['E1']['S']:+.2f} / "
              f"{100 * a['always_cme']['E2']['S']:+.2f} (GAP {100 * a['always_cme']['GAP']['S']:+.2f}, HO {100 * a['always_cme']['HO']['S']:+.2f}). "
              f"Timing null q95 E1 9.75 / E2 0.32 %/yr.")
    s = r["stop"]
    sc = s["cells"]

    def fs(e):
        c = sc[e]
        return f"D {c['D']:+.4f} R (4.0 {c['meanR0']:+.3f} -> 4.4 {c['meanR1']:+.3f}; p_hi {c['p_hi']:.3f}, p_lo {c['p_lo']:.3f}; {c['blocks']} blocks, {c['n0']} trades)"

    mix = s["exit_mix"]
    note_s = (f"Spec A on Binance 4h, STOP_K 4.4 vs 4.0 at fixed risk, randomisation test at 30-day blocks: E1 {fs('E1')}; E2 {fs('E2')}; E3 {fs('E3')}; "
              f"HO {fs('HO')}. Stop shares 4.0 -> 4.4: " + " / ".join(f"{mix[e]['k4.0']['stop_share']:.3f} -> {mix[e]['k4.4']['stop_share']:.3f}" for e in C.S_SEGS)
              + "; mean R of signal exits " + " / ".join(f"{mix[e]['k4.0']['mean_R_signal']:+.2f} -> {mix[e]['k4.4']['mean_R_signal']:+.2f}" for e in C.S_SEGS)
              + ". Companions (bootstrap at 30 days, flip at 10 days, k 4.2 and 5.0) all inconclusive. Post hoc level (STOPBN's truth).")
    for hid, res, cells, keys, note, fam_n, extra in (
            ("OVL-VENUE-SWITCH", v, vc, VK, note_v, "CARRY", {"timing_vs_null": v["timing_vs_null"], "arms": {k: {e: _k(c, VK) for e, c in x.items()} for k, x in a.items()},
                                                             "is_reading_seen": True, "counts": {e: {k: x for k, x in c.items()} for e, c in v["counts"].items()}}),
            ("OVL-STOP44-WS16", s, sc, SK, note_s, "TREND_OVERLAY", {"post_hoc_level": True, "block_days": s["block_days"], "exit_mix": mix,
                                                                   "boot_companion": s["boot_companion"], "flip_10d": s["flip_10d"], "arms_k": s["arms_k"]})):
        vd = res["verdict"]
        is_eras = ("E1", "E2") if hid == "OVL-VENUE-SWITCH" else C.S_IS
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            seg_cells = {e: _k(cells[e], keys) for e in is_eras} if key == "IS" else {"HO": _k(cells["HO"], keys)}
            rows.append(C.record(hid, seg, vd[seg], {
                **base, "kind": "overlay" if hid == "OVL-VENUE-SWITCH" else "overlay (post hoc level)", "prior": C.PRIOR[hid], "family": C.FAMILY[hid],
                "ledger_family": fam_n, "n_trials": {fam_n: M["n_trials"][fam_n], "PROGRAM": M["n_trials"]["PROGRAM"]}, "decisive_p": res["p_id"],
                "holm": M["holm"][hid], "sidak": M["sidak"][hid], "segment_verdicts": vd, "cells": seg_cells, "premise_power": pr["power"]["venue" if hid == "OVL-VENUE-SWITCH" else "stop"],
                "tier3a": bool(r["tier3a"][hid]), "tier3a_eligible": hid == "OVL-VENUE-SWITCH", **extra}, note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
