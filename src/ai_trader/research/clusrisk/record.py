"""CLUSRISK record step (bookkeeping, added after the registration; the registered statistics are run.py's, frozen at the premise).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusrisk.record '{"premise": "...", ...}'

posthoc()  LABELLED POST HOC diagnostics of OSA-CLUSRISK-BOOK (after the run; no verdict weight): ES5 differences with the XLMUSDT
           2024-11-07 long removed from both books (the trade that drives the sector book's worst E3 days), without trades with
           |net R| > 20, and on the marks of eventual losers only -> data/research/clusrisk/posthoc.json.
main()     Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
           D-CLUSRISK-P pooled (descriptive); MEC-CLUS-JOINTSTOP and OSA-CLUSRISK-BOOK llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import common as C

DATA = ("data/research/clusrisk/res.json; data/research/clusrisk/premise.json; data/research/clusrisk/premise_a.json; data/research/clusrisk/premise_b.json; "
        "data/research/clusrisk/premise_c.json; data/research/clusrisk/premise_nulls_a.json; data/research/clusrisk/premise_nulls_b.json; "
        "data/research/clusrisk/posthoc.json; research/reports/clusrisk_2027-01-01.md")
KEYS = ("rho", "n_same", "j_same", "p_same", "pbar", "hi", "lo", "lb_cal", "ub_cal", "D", "ES5_lab", "ES5_clus", "days", "p_hi", "p_lo", "pass", "contra",
        "n_eligible", "j_eligible")
KIND = {"MEC-CLUS-JOINTSTOP": "mechanical", "OSA-CLUSRISK-BOOK": "own structural vs alternative"}


def _k(c: dict) -> dict:
    return {k: c.get(k) for k in KEYS if k in c}


def posthoc() -> dict:
    from ai_trader.research.edge20 import book as B

    from . import premise as PR

    L = PR.load_all()
    cd, K, oidx = L["cd"], L["K"], L["oidx"]
    TD = PR.trade_days(L)
    a0 = B.run_book(cd, oidx, K.table("sector"))["admitted"]
    a1 = B.run_book(cd, oidx, K.table(C.PART))["admitted"]
    R = cd["R"]
    xlm = np.array([t["symbol"] == "XLMUSDT" and C.iso(t["entry_ms"]).startswith("2024-11-07") for t in cd["trades"]])
    big = np.nan_to_num(np.abs(R), nan=0) > 20
    los = np.nan_to_num(R, nan=0) <= 0
    out: dict = {"label": "post hoc (after the run; no verdict weight)", "xlm_trade": {}, "big_R_trades": int(big.sum())}
    i = int(np.flatnonzero(xlm)[0])
    t = cd["trades"][i]
    out["xlm_trade"] = {"entry": C.iso(t["entry_ms"]), "exit": C.iso(t["exit_ms"]), "net_r": float(t["net_r"]), "in_sector_book": bool(a0[i]), "in_lab_book": bool(a1[i])}
    for name, keep in (("without_xlm_trade", ~xlm), ("without_abs_R_gt_20", ~big), ("losers_only", los)):
        out[name] = {}
        for e in C.SEGS:
            d0, d1 = C.era_days(e)
            s0, s1 = PR.book_series(TD, a0 & keep, d0, d1), PR.book_series(TD, a1 & keep, d0, d1)
            out[name][e] = {"ES5_lab": C.es(s0), "ES5_clus": C.es(s1), "D": C.es(s1) - C.es(s0)}
    d0, d1 = C.era_days("E3")
    s0 = PR.book_series(TD, a0, d0, d1)
    worst = np.argsort(s0)[:int(np.ceil(0.05 * (d1 - d0)))]
    m = xlm[TD["t"]] & (TD["d"] >= d0) & (TD["d"] < d1)
    xs = np.zeros(d1 - d0)
    np.add.at(xs, TD["d"][m] - d0, TD["v"][m])
    out["E3_sector_worst_days_xlm_share"] = float(xs[worst].sum() / s0[worst].sum())
    C.save("posthoc.json", out)
    C.log("[posthoc]", out)
    return out


def main(commits: dict) -> list[dict]:
    pr, pa, pb, pc = C.load("premise.json"), C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    r = C.load("res.json")
    ph = C.load("posthoc.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **commits}
    M = r["multiplicity"]
    fam = M["ledger_family"]
    rows = [C.record("D-CLUSRISK-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": pr["n_pass"], "checks": pr["n_checks"], "check_detail": pr["checks"],
        "rb1": pa["rb1"], "rb1_clusx": pc, "census": pa["census"], "mec_null": pa["null"], "nominal_rule": pa["nominal_rule"], "osa_null": pb["null"],
        "diff_days_share": pb["diff_days_share"], "power": pr["power"], "ip1": pr["ip1"]},
        note=("CLUSRISK premise outputs (descriptive): RB-1 exact (EDGE20 trades 560 / 469 / 790 / 131, D-CLUSBLOCK counts, admitted hashes; CLUSX E3 D +0.0929); "
              "same-cluster same-direction pairs 184 / 154 (HO 78); amendment 1: the first run's relabel thresholds false-passed 9.5-17.3 % on renamed-coin "
              "worlds -> widest thresholds over three structures; nominal block bootstrap calibrated (<= 4.7 %); OSA placebo-pair thresholds set by the sector "
              "structure; powers MEC 0.89 / 0.84 at a true 2.0 (HO 0.36), OSA 0.00 (HO 0.01) -> two -L later reads."),
        data=DATA, registry=reg)]
    mc, oc = r["mec"], r["osa"]
    note_mc = ("Concurrent same-direction spec A trades (Binance 4h universe L, k 4.0) on coins in the same frozen CLUSX 'lab' cluster: joint stop within 24 h "
               "rho = " + " / ".join(f"{mc['cells'][e]['rho']:.2f} ({mc['cells'][e]['j_same']} of {mc['cells'][e]['n_same']})" for e in C.SEGS)
               + " (E1 / E2 / E3 / HO; comparator pbar " + " / ".join(f"{mc['cells'][e]['pbar']:.3f}" for e in C.SEGS) + "); every ratio > 1 but below the 1.5 "
               "floor and the renamed-coin thresholds (E2 1.625, E3 1.696; calibrated lower bounds 0.78 / 0.82) -> inconclusive / inconclusive. Arms: 'all' "
               + " / ".join(f"{mc['arms'][e]['partition_all']['rho']:.2f}" for e in C.SEGS) + ", same label " + " / ".join(f"{mc['arms'][e]['same_label']['rho']:.2f}" for e in C.SEGS)
               + ", 12 h " + " / ".join(f"{mc['arms'][e]['win_12h']['rho']:.2f}" for e in C.SEGS) + "; opposite direction about 0 (1 joint stop in 177 pairs); "
               "two-btc_beta pairs vs pbar " + " / ".join(f"{mc['arms'][e]['both_btc_beta_vs_eligible']['ratio_to_pbar']:.2f}" for e in C.SEGS) + ".")
    note_oc = ("3-slot book ES5 of daily marked-to-market net R, cluster clause minus sector clause: D " + " / ".join(f"{oc['cells'][e]['D']:+.3f}" for e in C.SEGS)
               + " R per day (E1 / E2 / E3 / HO); E3 passes (D +1.374 > hi 1.150, p 0.040), E2 does not (hi 2.216) -> IS inconclusive, HO inconclusive. "
               "LABELLED POST HOC: the E3 pass is one trade, the XLMUSDT 2024-11-07 long (+66.4 R, held only by the sector book), whose giveback from its peak "
               f"makes {ph['E3_sector_worst_days_xlm_share'] * 100:.0f} % of the sector book's worst-5 % E3 day losses; without it E3 D = "
               f"{ph['without_xlm_trade']['E3']['D']:+.3f}; on eventual losers' marks D = " + " / ".join(f"{ph['losers_only'][e]['D']:+.3f}" for e in C.SEGS)
               + ". ES5 of R-unit marks measures open winners' giveback, not joint losses (a metric flaw disclosed; the registered verdict stands).")
    for hid, res, note in (("MEC-CLUS-JOINTSTOP", mc, note_mc), ("OSA-CLUSRISK-BOOK", oc, note_oc)):
        vd = res["verdict"]
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            es = C.IS if key == "IS" else ("HO",)
            extra = {"arms": {e: res["arms"][e] for e in es}}
            if hid == "OSA-CLUSRISK-BOOK":
                extra["companions"] = {e: res["companions"][e] for e in es}
                extra["posthoc_labelled"] = {k: ({e: v[e] for e in es} if isinstance(v, dict) and "E3" in v else v) for k, v in ph.items()}
            rows.append(C.record(hid, seg, vd[seg], {
                **base, "kind": KIND[hid], "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "ledger_family": fam,
                "n_trials": M["n_trials"], "decisive_p_hi": M["p_decisive_hi"][hid], "decisive_p_lo": M["p_decisive_lo"][hid],
                "holm_hi": M["holm_hi"][hid], "holm_lo": M["holm_lo"][hid], "sidak_hi": M["sidak_hi"][hid], "sidak_lo": M["sidak_lo"][hid],
                "segment_verdicts": vd, "cells": {e: _k(res["cells"][e]) for e in es}, "tier3a": False, "tier3a_eligible": False, **extra},
                note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    if sys.argv[1:2] == ["posthoc"]:
        posthoc()
    else:
        main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
