"""TSTOPX record step (bookkeeping, added after the registration; the registered statistics are run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopx.record '{"premise": "...", ...}'

Eight rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-TSTOPX-P and
D-SLOTBIND pooled (descriptive); MEC-TSTOP-R72SIGN, OVL-TSTOPCOND-WS16 and OVL-TSTOPSLOT-WS16 llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

from . import common as C

DATA = ("data/research/tstopx/res.json; data/research/tstopx/premise.json; data/research/tstopx/premise_a.json; data/research/tstopx/premise_b.json; "
        "data/research/tstopx/premise_nulls_a.json; data/research/tstopx/premise_nulls_b.json; research/reports/tstopx_2027-01-01.md")
KEYS = ("lw", "l", "w", "hi", "lo", "floor", "D", "t", "p_hi", "p_lo", "pass", "contra", "n", "winners", "losers", "blocks", "meanR_signal", "meanR_cond",
        "cut", "S_sig", "S_72", "n_sig", "n_72", "days")


def _k(c: dict) -> dict:
    return {k: c.get(k) for k in KEYS if k in c}


def main(commits: dict) -> list[dict]:
    pr, pa, pb = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json")
    r = C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    M = r["multiplicity"]
    rows = [C.record("D-TSTOPX-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"], "check_detail": pr["checks"],
        "rb1_tstop": pa["rb1_tstop"], "rb1_edge20": pa["rb1_edge20"], "rb1_edge20_thresholds": pa["rb1_edge20_thresholds"], "rb1_clusblock": pb["rb1_clusblock"],
        "planted": pb["planted"], "counts": pa["counts"], "mec_null": pa["mec_null"], "slot_null": pb["slot_null"], "power": pr["power"], "ip1": pr["ip1"]},
        note=("TSTOPX premise outputs (descriptive): RB-1 exact on TSTOP's bn cells and EDGE20's counts, D, thresholds, null t values and book counts; "
              "recycling verified on a planted stream; MEC circular-shift rank-world thresholds (the naive z test false-passes up to 12.5 %); the slot "
              "overlay's label-swap test false-passes 7.4-14.0 % -> design-null t; powers: MEC 0.97-0.98 per IS era at a true 0.30, HO 0.47; overlays "
              "near 5 % -> three -L later reads."),
        data=DATA, registry=reg)]
    sb = {e: {**r["slotbind"]["premise"][e], **r["slotbind"]["cond"][e]} for e in C.SEGS}
    rows.append(C.record("D-SLOTBIND", "pooled", "inconclusive", {**base, "result": "descriptive", "n_trials_counted": False, "rows": sb},
        note=("Slot occupancy of spec A's 3-slot first-come book (no class cap) on Binance universe L, admitted / share of hours with 3 open: signal exit "
              + " / ".join(f"{sb[e]['signal|none']['admitted']} / {sb[e]['signal|none']['share_full']:.2f}" for e in C.SEGS) + "; 72 h stop (recycled) "
              + " / ".join(f"{sb[e]['72|none']['admitted']} / {sb[e]['72|none']['share_full']:.2f}" for e in C.SEGS) + "; conditional 72 h "
              + " / ".join(f"{sb[e]['cond72|none']['admitted']} / {sb[e]['cond72|none']['share_full']:.2f}" for e in C.SEGS) + "; 1,200 h "
              + " / ".join(f"{sb[e]['1200|none']['admitted']} / {sb[e]['1200|none']['share_full']:.2f}" for e in C.SEGS) + " (E1 / E2 / E3 / HO)."),
        data=DATA, registry=reg))
    mc, cc, sl = r["mec"], r["cond"], r["slot"]
    note_mc = ("Spec A trades open at the 72 h mark (Binance 4h, k 4.0): l - w " + " / ".join(f"{mc['cells'][e]['lw']:+.3f} (l {mc['cells'][e]['l']:.2f}, w {mc['cells'][e]['w']:.2f})" for e in C.SEGS)
               + " (E1 / E2 / E3 / HO); every era far above its rank-world hi (p_hi <= 0.011) but E3 below the registered 0.20 floor -> IS inconclusive, HO "
                 "inconclusive (HO passes alone; HO supports needs IS). 17-24 % of winners are under water at 72 h and carry 9-22 % of winner R; arms: 48 h "
               + " / ".join(f"{mc['arms'][e]['mark_48h']['lw']:+.2f}" for e in C.SEGS) + ", 120 h " + " / ".join(f"{mc['arms'][e]['mark_120h']['lw']:+.2f}" for e in C.SEGS) + ".")
    note_cc = ("Conditional 72 h stop (exit only if under water) vs signal exit, identical entries: D " + " / ".join(f"{cc['cells'][e]['D']:+.3f} (t {cc['cells'][e]['t']:+.2f})" for e in C.SEGS)
               + " R per trade (E1 / E2 / E3 / HO); negative everywhere, no era beyond EDGE20's lo -> inconclusive. Cut winners lose "
               + " / ".join(f"{cc['parts'][e]['mean_d_cut_winners']:+.1f}" for e in C.SEGS) + " R each, cut losers gain " + " / ".join(f"{cc['parts'][e]['mean_d_cut_losers']:+.2f}" for e in C.SEGS)
               + " R each. Better than the unconditional 72 h stop in every era (EDGE20 D -0.178 / -0.740 / -0.147 / -0.452). Miscalibrated companions (flip, bootstrap-t) contradict in E3 only (no weight).")
    note_sl = ("3-slot book (no class cap), 72 h stop with recycled slots vs signal exit: D " + " / ".join(f"{sl['cells'][e]['D']:+.4f} (t {sl['cells'][e]['t']:+.2f})" for e in C.SEGS)
               + " R per day (E1 / E2 / E3 / HO); trades " + " / ".join(f"{sl['cells'][e]['n_sig']} -> {sl['cells'][e]['n_72']}" for e in C.SEGS)
               + "; negative everywhere, inconclusive. Arms: conditional with recycling " + " / ".join(f"{sl['arms'][e]['cond72_none']['D']:+.3f}" for e in C.SEGS)
               + "; post hoc 1,200 h " + " / ".join(f"{sl['arms'][e]['1200_none_posthoc']['D']:+.3f}" for e in C.SEGS) + ".")
    for hid, res, note in (("MEC-TSTOP-R72SIGN", mc, note_mc), ("OVL-TSTOPCOND-WS16", cc, note_cc), ("OVL-TSTOPSLOT-WS16", sl, note_sl)):
        vd = res["verdict"]
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            es = C.IS if key == "IS" else ("HO",)
            extra = {"arms": {e: res["arms"][e] for e in es}}
            if hid == "MEC-TSTOP-R72SIGN":
                extra["desc"] = {e: res["desc"][e] for e in es}
            if hid == "OVL-TSTOPCOND-WS16":
                extra.update({"parts": {e: res["parts"][e] for e in es}, "companions": {e: res["companions"][e] for e in es}, "ho_with_open": res["ho_with_open"]})
            rows.append(C.record(hid, seg, vd[seg], {
                **base, "kind": C.KIND[hid], "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "ledger_family": M["ledger_family"][hid],
                "n_trials": {M["ledger_family"][hid]: M["n_trials"][M["ledger_family"][hid]], "PROGRAM": M["n_trials"]["PROGRAM"]},
                "decisive_p_hi": M["p_decisive_hi"][hid], "decisive_p_lo": M["p_decisive_lo"][hid], "holm_hi": M["holm_hi"][hid], "holm_lo": M["holm_lo"][hid],
                "sidak_hi": M["sidak_hi"][hid], "sidak_lo": M["sidak_lo"][hid], "segment_verdicts": vd, "cells": {e: _k(res["cells"][e]) for e in es},
                "tier3a": bool(r["tier3a"][hid]), "tier3a_eligible": hid.startswith("OVL"), **extra},
                note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
