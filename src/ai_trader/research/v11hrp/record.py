"""V11HRP bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11hrp.record
"""

from __future__ import annotations

from . import common as C


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def record() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    nt, npg = C.n_trials("TREND"), C.n_trials("PROGRAM")
    fam = C.ledger_family(C.FAMILY)
    rows = []
    h = "OVL-V11-HRP"
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        c, ln, p = res["cells"][ck], res["lines"][ck], res["p"][ck]
        m = {"D": c["D"], "sharpe_hrp": c["sa"], "sharpe_v11": c["sb"], "n_days": c["n"], "lo": ln["lo"], "hi": ln["hi"],
             "placebo_lo": ln["placebo_lo"], "placebo_hi": ln["placebo_hi"], "boot_lo": ln["boot_lo"], "boot_hi": ln["boot_hi"],
             "p_hi": p["p_hi"], "p_lo": p["p_lo"], "decisive_p": p["p_hi"], "corr_IS": res["corr_IS"],
             "sidak_trend": sidak(p["p_hi"], nt), "sidak_program": sidak(p["p_hi"], npg), "n_trend": nt, "n_program": npg,
             "ledger_family": fam, "prior": C.PRIOR[h], "tier3a": False, "post_hoc": False,
             "power_0.10_haircut": pr["nulls"]["power"]["0.1"]["IS_haircut"],
             "perf_hrp": res["perf"]["hrp"][ck], "perf_v11": res["perf"]["v11"][ck],
             "arms": {a: {"D": v["cells"][ck]["D"], "lo": v["lines"][ck]["lo"], "hi": v["lines"][ck]["hi"]} for a, v in res["arms"].items()}}
        if ck == "IS":
            m["periods"] = {q: {"D": res["cells"][q]["D"], "lo": res["lines"][q]["lo"], "hi": res["lines"][q]["hi"]} for q in C.PERIODS}
            m["bare_nw_t_volmatched"] = res["bare_nw_t_volmatched_IS"]
            m["ann_diff_volmatched"] = res["ann_diff_volmatched_IS"]
            m["class_budget_IS"] = res["class_budget_IS"]
        note = (f"V11HRP {h} {seg}: HRP (single linkage, week-sum corr) vs V11 1/n budgets, net Sharpe {c['sa']:.3f} vs {c['sb']:.3f}, "
                f"D {c['D']:+.3f} vs lines {ln['lo']:.3f} / {ln['hi']:.3f}; p_hi {p['p_hi']:.3f}; arms ward {res['arms']['ward']['cells'][ck]['D']:+.3f}, "
                f"daily corr {res['arms']['daily_corr']['cells'][ck]['D']:+.3f}, 2x costs {res['arms']['cost_2x']['cells'][ck]['D']:+.3f}")
        rows.append(C.record(h, seg, res["verdicts"][seg], m, note, data="data/research/v11hrp/res.json"))
    rows.append(C.record("D-V11HRP-P", "llm_in_sample", "inconclusive",
                         {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "registered": pr["registered"],
                          "ip1": pr["nulls"]["ip1"], "tier3a": False}, "V11HRP premise descriptive (placeholder verdict)",
                         data="data/research/v11hrp/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    record()
