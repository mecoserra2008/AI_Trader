"""EUHOL result rows (block rules as registered, b54eb22).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.euhol.record <registration commit> <premise commit>

D-EUHOL-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-EUHOL-CRY and
MEC-IEV-EUHOL: llm_in_sample and clean_holdout (HO 1 day: inconclusive by construction), Holm within EUHOL, Sidak at ledger
n_trials(FORECAST / OPTIONS) and PROGRAM as harsh readings. The later reads write nothing today (euhol.later.read after
2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C


def _arm(v: dict) -> dict:
    if not v.get("n"):
        return {"n": 0}
    return {"n": v["n"], "mean": v["mean"], "cell_means": v["cell_means"], "p_low_max": v["p_low_max"], "p_high_max": v["p_high_max"]}


def main(reg: str, prem: str) -> None:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abce"}
    R = C.load("res.json")
    a, b, c = P["a"], P["b"], P["c"]
    C.record("D-EUHOL-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "DESKAUD",
              "all_pass": pr["all_pass"], "checks": pr["checks"], "uk": a["uk"], "hand": a["hand"], "registered_vs_hand": a["registered_vs_hand"],
              "registered_counts": a["registered_counts"], "registered_by_category_IS": a["registered_by_category_IS"],
              "registered_after_nyse_holiday_IS": a["registered_after_nyse_holiday_IS"],
              "coverage": {h: {k: v for k, v in x.items() if k != "usable_days"} for h, x in a["coverage"].items()},
              "european_days_in_parent_matched_sets": a["european_days_in_parent_matched_sets"],
              "ushol_lr_without_european_matched_days": R["ushol_lr_without_european_matched_days"],
              "rb1": {k: v for k, v in b.items() if k != "checks"},
              "ps1d": {h: {"IS": {k: v for k, v in c[h]["IS"].items()}, "HO_n": c[h]["HO"]["n"], "later_2027": c[h]["later_2027"]}
                       for h in ("MEC-EUHOL-CRY", "MEC-IEV-EUHOL")},
              "pins": P["e"]["pins"]},
             note=("EUHOL premise outputs: the ideation's Easter-date hand list reproduces the pilot's 54 days but holds one non-holiday "
                   "(2020-05-04) and misses 16 published days (UK substitutes and proclaimed days, German Unity Day); registered calendar "
                   "TARGET2 OR England-and-Wales OR German nationwide, NYSE open: RV24 18 / 12 / 15, w1 7 / 17 / 12 / 15, HO 1; European days "
                   "filled 22 of USHOL's 309 matched slots (excluding them moves USHOL's pooled lr -0.678 -> -0.696); RB-1 USHOL era lr and "
                   "HOLOPT pooled lev -0.159658 equal to 1e-12; every single null family liberal on another's worlds (up to 13.9 %), "
                   "registered lines the most conservative (sizes <= 0.060); HO 1 day -> two later reads (descriptive placeholder verdict)"),
             data="data/research/euhol/premise.json", registry=registry)
    holm = R["holm_IS"]
    for hid in ("MEC-EUHOL-CRY", "MEC-IEV-EUHOL"):
        r = R[hid]
        fam = family_of(C.FAMILY[hid], root=root)
        nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
        p = r["decisive_p_IS"]
        sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
        I = r["IS"]
        thr = c[hid]["IS"]["thr"]
        cells = ", ".join(f"{s} {m:+.3f} ({I['cnt'][s]} days, line {thr['cell_q95'][s]:.3f})" for s, m in I["cell_means"].items())
        arms = {k: _arm(v) for k, v in R["arms"][hid].items()}
        common = {"registered": reg, "premise_commit": prem, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY[hid], "prior": C.PRIOR[hid]}
        va, vb = r["verdict"]["llm_in_sample"], r["verdict"]["clean_holdout"]
        what = "ln RV24 (bn1h BTCUSDT UTC day)" if hid == "MEC-EUHOL-CRY" else "ln w1 (OPTREL's BTC D+1 ATM implied variance at 08:00 UTC)"
        C.record(hid, "llm_in_sample", va,
                 common | {"rule": I["rule"], "mean": I["mean"], "cell_means": I["cell_means"], "cnt": I["cnt"], "lines": thr,
                           "p_low": I["p_low"], "p_high": I["p_high"], "decisive_p": p, "holm_programme": holm[hid], "sidak": sid,
                           "loo_range": I["loo_range"], "per_day": I["per_day"], "thr_equals_premise": r["thr_equals_premise"],
                           "arms": arms, "power_premise": c[hid]["IS"]["power"]},
                 note=(f"EUHOL {hid} llm_in_sample: {va}; x = {what} on European bank holidays with a NYSE session minus matched days "
                       f"(USHOL's frozen rule, NYSE and European days excluded): pooled {I['mean']:+.4f} on {I['n']} days against the pass line "
                       f"{thr['pass_q05']:.4f} / contradiction line {thr['contra_q95']:.4f} (most conservative of three null families); {cells}; "
                       f"p_low max over families {p:.4f}; Holm {holm[hid]:.4f}; Sidak {fam} {sid['family']:.3f}, PROGRAM {sid['program']:.3f}. "
                       f"Arms (no weight) in metrics."),
                 data="data/research/euhol/res.json", registry=registry)
        ho = r["HO"]
        C.record(hid, "clean_holdout", vb,
                 common | {"n": ho["n"], "per_day": ho["per_day"], "mean": ho["mean"], "rule": ho["rule"], "later_read": f"{hid}-L"},
                 note=(f"EUHOL {hid} clean_holdout: {vb} by construction: HO holds {ho['n']} day (2026-08-31, x {ho['mean']:+.4f}); the rule needs "
                       f">= 3 days; the out-of-sample test is the later read {hid}-L (2027, read on or after 2028-01-10)."),
                 data="data/research/euhol/res.json", registry=registry)
        C.log(hid, va, vb)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
