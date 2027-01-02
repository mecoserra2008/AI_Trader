"""ROBTIME bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends),
and the programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.robtime.record [rows|diary]
"""

from __future__ import annotations

import json
import sys

from . import common as C


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    tr, pr = C.load("res_trait.json"), C.load("premise.json")
    fr = C.load("res_filter.json")
    npg = C.n_trials("PROGRAM")
    lf = C.ledger_family(C.FAMILY)
    nf = C.n_trials(lf)
    out = []
    hid = "TRT-FUT-TRENDPERSIST"
    pm, ho, arms = tr["primary"], tr["ho"], tr["arms"]
    base = {"n_family": nf, "n_program": npg, "ledger_family": lf, "registry_family": C.FAMILY, "prior": C.PRIOR[hid], "tier3a": False,
            "post_hoc": False}
    m_is = {**base, "R": pm["R"], "rhos": pm["rhos"], "n_per_transition": pm["n_per_transition"], "lo": pm["lines"]["lo"],
            "hi": pm["lines"]["hi"], "lines": pm["lines"], "p_hi": pm["p_hi"], "p_lo": pm["p_lo"], "decisive_p": pm["p_hi"],
            "holm": pm["p_hi"], "sidak_family": sidak(pm["p_hi"], nf), "sidak_program": sidak(pm["p_hi"], npg),
            "p_boot_le0": pm["p_boot_le0"], "block_sharpe_dispersion": pm["block_sharpe_dispersion"],
            "block_sharpe_median": pm["block_sharpe_median"],
            "arms": {k: ({c: {"R": v["R"], "reading": v["reading"]} for c, v in a.items()} if k == "per_class"
                         else {"R": a["R"], "reading": a["reading"], "rhos": a.get("rhos")}) for k, a in arms.items()}}
    note = (f"ROBTIME {hid} llm_in_sample: mean Spearman rho over six 3-year transitions R {pm['R']:+.3f} vs lines {pm['lines']['lo']:+.3f} / "
            f"{pm['lines']['hi']:+.3f} (PERM median {pm['lines']['perm'][1]:+.3f}, AR0 {pm['lines']['ar0'][1]:+.3f}); rhos "
            + " / ".join(f"{x:+.2f}" for x in pm["rhos"]) + f"; within-class arm {arms['within_class']['R']:+.3f} ({arms['within_class']['reading']})")
    out.append(C.record(hid, "llm_in_sample", tr["verdicts"]["llm_in_sample"], m_is, note, data="data/research/robtime/res_trait.json"))
    m_ho = {**base, "rho": ho["rho"], "n": ho["n"], "lo": ho["lines"]["lo"], "hi": ho["lines"]["hi"], "lines": ho["lines"], "p_hi": ho["p_hi"]}
    out.append(C.record(hid, "clean_holdout", tr["verdicts"]["clean_holdout"], m_ho,
                        f"ROBTIME {hid} clean_holdout: rho(2023-25, 2026-07..12) {ho['rho']:+.3f} vs lines {ho['lines']['lo']:+.3f} / {ho['lines']['hi']:+.3f}; later read TRT-FUT-TRENDPERSIST-L",
                        data="data/research/robtime/res_trait.json"))
    hid = "OVL-V11-PERSISTFILT"
    if fr.get("skipped"):
        for seg in ("llm_in_sample", "clean_holdout"):
            out.append(C.record(hid, seg, "inconclusive", {**base, "prior": C.PRIOR[hid], "skipped": True, "reason": fr["reason"]},
                                f"ROBTIME {hid} {seg}: not run ({fr['reason']})", data="data/research/robtime/res_filter.json"))
    else:
        for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            c, ln, p = fr["cells"][ck], fr["lines"][ck], fr["p"][ck]
            m = {**base, "prior": C.PRIOR[hid], "D": c["D"], "sharpe_filtered": c["sa"], "sharpe_v11": c["sb"], "n_days": c["n"],
                 "lo": ln["lo"], "hi": ln["hi"], "placebo_lo": ln["placebo_lo"], "placebo_hi": ln["placebo_hi"], "boot_lo": ln["boot_lo"],
                 "boot_hi": ln["boot_hi"], "p_hi": p["p_hi"], "p_lo": p["p_lo"], "decisive_p": p["p_hi"], "holm": p["p_hi"],
                 "sidak_family": sidak(p["p_hi"], nf), "sidak_program": sidak(p["p_hi"], npg), "tau_mult": fr["tau_mult"],
                 "corr_IS": fr["corr_IS"], "perf_filtered": fr["perf"]["filtered"][ck], "perf_v11": fr["perf"]["v11"][ck]}
            if ck == "IS":
                m["periods"] = {q: {"D": fr["cells"][q]["D"], "lo": fr["lines"][q]["lo"], "hi": fr["lines"][q]["hi"]} for q in C.PERIODS}
                m["arms"] = {k: {"D": {q: v["cells"][q]["D"] for q in C.CELLS}, "reading_is": v["reading_is"]} for k, v in fr["arms"].items()}
                m["dropped_per_year"] = {Y: v["n_dropped"] for Y, v in fr["schedule"].items()}
            note = (f"ROBTIME {hid} {seg}: net Sharpe filtered {c['sa']:.3f} vs V11 {c['sb']:.3f}, D {c['D']:+.3f} vs lines {ln['lo']:+.3f} / "
                    f"{ln['hi']:+.3f}; p_hi {p['p_hi']:.3f}")
            if ck == "IS":
                note += "; P1 / P2 / P3 D " + " / ".join(f"{fr['cells'][q]['D']:+.3f}" for q in C.PERIODS)
            out.append(C.record(hid, seg, fr["verdicts"][seg], m, note, data="data/research/robtime/res_filter.json"))
    b = pr["build"]
    out.append(C.record("D-PERSIST-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "registered": pr["registered"], "rb1": b["rb1"],
                         "counts": {k: {kk: v[kk] for kk in ("weeks_per_block", "markets_per_transition")} for k, v in b["counts"].items()},
                         "filter_totals": b["filter_totals"], "ip1": pr["ip1"], "tier3a": False},
                        "ROBTIME premise descriptive (placeholder verdict)", data="data/research/robtime/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


def diary() -> None:
    d = json.loads((C.SCR / "diary.json").read_text(encoding="utf-8"))
    for kind, title, body in d:
        C.diary(kind, title, body, hyps=("TRT-FUT-TRENDPERSIST", "OVL-V11-PERSISTFILT"))
    C.log("[diary]", len(d))


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
