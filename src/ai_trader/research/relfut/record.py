"""RELFUT record step (bookkeeping only; the statistics are run.stats', frozen at the premise commit 46f5128).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relfut.record

Writes 9 rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each written line captured for the
commit): D-RELFUT-P pooled (descriptive), and llm_in_sample / clean_holdout rows of MEC-RELDAY-ZN, REP-FOMCDAY-ZN, MEC-RELDAY-FXM and
MEC-RELDAY-ES. Adds one post hoc descriptive (labelled, no verdict weight): leave-one-event-out ranges of each era's RR.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as DA
from . import design as DE

DATA = "data/research/relfut/res_relfut.json; data/research/relfut/premise.json; research/reports/relfut_2026-12-30.md"
COMMITS = {"premise_commit": "46f5128", "registered_commit": "edd37e5", "ledger_commit": "1fb6a3c"}


def loo(pairs: list[dict]) -> dict:
    evs = sorted({p["event"] for p in pairs})
    out = {}
    for e in evs:
        q = [p for p in pairs if p["event"] != e]
        out[e] = float(sum(p["S"] for p in q) / sum(np.mean(p["b"]) for p in q))
    lo = min(out, key=out.get)
    return {"min": out[lo], "min_without": lo, "max": max(out.values()), "without_each": out}


def post_hoc() -> dict:
    tabs = {s: DA.table(s) for s in C.FUTURES}
    cal = C.calendar()
    out = {}
    for h in C.IDS:
        sp = C.SPEC[h]
        pp = DE.pairs(sp["insts"], sp["kinds"], sp["eras"], tables=tabs, cal=cal)["pairs"]
        out[h] = {e: loo(DE.by_seg(pp, e)) for e in (*sp["eras"], "GAP", "HO")}
    return out


def _prim(r: dict) -> dict:
    keep = ("rr", "lb95", "ub95", "p_boot", "p_cal", "pass", "fail", "boot_pass", "boot_fail", "events", "months", "pairs", "thr", "glm")
    return {k: r[k] for k in keep if k in r}


def _arms(a: dict) -> dict:
    return {k: {e: {x: v.get(x) for x in ("rr", "lb95", "ub95", "events")} for e, v in d.items()} for k, d in a.items()
            if not k.startswith("per_event")}


def main() -> list[dict]:
    pr = C.load("premise.json")
    res = C.load("res_relfut.json")
    ph = post_hoc()
    C.save("post_hoc_loo.json", ph)
    reg = C.origin_registry()
    n = res["n_trials"]
    base = {"charter": "v4", **COMMITS, "ledger_family": "FORECAST", "registry_family": "DESKAUD",
            "rule": "calibrated design-null (an era passes iff RR >= 1 and RR > its null's q95 at RR 1; fails iff RR < the independent null draw's q05)"}
    rows = [C.record("D-RELFUT-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "bug": False, "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()),
        "checks": len(pr["checks"]), "power": pr["power"], "thresholds": pr["thresholds"], "counts": pr["counts"],
        "rb1": {"MEC-FOMCDAY-ETF_pooled": [1.0902, 2.8292, 0.9701, 5.8824], "ivv_qqq_pooled": [0.8919, 2.5992, 0.7004, 6.9393],
                "matching_pairs_equal": 158},
        "amendments": ["validity without volume (volume 0 on real-price rows); strict-QA arm",
                       "calibrated design-null rule instead of the month-block bootstrap rule (false contradictions 10-32 % under the null)",
                       "primary FOMC = scheduled statements; unscheduled mapped to bars as an arm",
                       "two-sample Monte Carlo tolerance (0.0544) for the null check"]},
        note="RELFUT premise outputs (commit 46f5128; 83 / 83 checks). RB-1 exact: FOMCX's MEC-FOMCDAY-ETF era ratios (1.0902 / 2.8292 / 0.9701 / 5.8824) and matching; release counts 70 / 59 / 21 / 12 (CPI / NFP) and 24 / 23 / 20 / 8 / 4 (scheduled FOMC); ES daily close = 16:00 ET settlement. Amendments before registration: validity without volume, calibrated design-null rule, scheduled FOMC only, two-sample MC tolerance.",
        data=DATA, registry=reg)]
    for h in C.IDS:
        R = res[h]
        eras = tuple(C.SPEC[h]["eras"])
        prim = {e: _prim(R["primary"][e]) for e in R["primary"]}
        m_common = {**base, "kind": "mechanical", "prior": C.PRIOR[h], "family": "DESKAUD", "pre_stated_effect": C.EFFECT[h],
                    "eras": {e: R["primary"][e]["rr"] for e in R["primary"]}, "holm_IS": res["holm_IS"]["holm"][h],
                    "sidak_IS": res["sidak_IS"][h], "n_trials": n, "premise_power": res["premise_power"][h],
                    "post_hoc_loo": {e: {"min": ph[h][e]["min"], "min_without": ph[h][e]["min_without"], "max": ph[h][e]["max"]} for e in ph[h]},
                    "arms": _arms(R["arms"])}
        txt_is = "; ".join(f"{e} RR {R['primary'][e]['rr']:.3f} (thr {R['primary'][e]['thr']['pass_q95']:.3f} / {R['primary'][e]['thr']['fail_q05']:.3f}, "
                           f"p_cal {R['primary'][e]['p_cal']:.2g}, boot [{R['primary'][e]['lb95']:.2f}, {R['primary'][e]['ub95']:.2f}], "
                           f"{R['primary'][e]['events']} events)" for e in (*eras, "GAP"))
        rows.append(C.record(h, "llm_in_sample", R["verdict"]["llm_in_sample"], {**m_common, "primary": {e: prim[e] for e in (*eras, "GAP")}},
                             note=f"{h} IS ({'every IS era must pass'}): {txt_is}. Holm (RELFUT, 4 ids) {res['holm_IS']['holm'][h]:.3g}; "
                                  f"Sidak FORECAST {n['FORECAST']} {res['sidak_IS'][h]['FORECAST']:.3g}. GAP reported, no verdict weight.",
                             data=DATA, registry=reg))
        ho = R["primary"]["HO"]
        rows.append(C.record(h, "clean_holdout", R["verdict"]["clean_holdout"], {**m_common, "primary": {"HO": prim["HO"]}},
                             note=f"{h} HO 2026-07-01 .. 12-21: RR {ho['rr']:.3f} (thr {ho['thr']['pass_q95']:.3f} / {ho['thr']['fail_q05']:.3f}, "
                                  f"p_cal {ho['p_cal']:.2g}, boot [{ho['lb95']:.2f}, {ho['ub95']:.2f}], {ho['events']} events); "
                                  f"HO supports only if the IS row supports.",
                             data=DATA, registry=reg))
    C.log("recorded", len(rows))
    return rows


if __name__ == "__main__":
    main()
