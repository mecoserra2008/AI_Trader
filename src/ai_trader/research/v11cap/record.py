"""V11CAP bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends),
and the programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11cap.record [rows|diary]
"""

from __future__ import annotations

import json
import sys

from . import common as C

H_ID = "OVL-V11-EQCAP"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    npg = C.n_trials("PROGRAM")
    lf = C.ledger_family(C.FAMILY)
    nf = C.n_trials(lf)
    out = []
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        p = res["p"][ck]
        ln, c = res["lines"][ck], res["cells"][ck]
        pc, pv = res["perf"]["capped"][ck], res["perf"]["v11"][ck]
        m = {"D": c["D"], "sharpe_capped": c["sa"], "sharpe_v11": c["sb"], "n_days": c["n"], "lo": ln["lo"], "hi": ln["hi"],
             "placebo_lo": ln["placebo_lo"], "placebo_hi": ln["placebo_hi"], "boot_lo": ln["boot_lo"], "boot_hi": ln["boot_hi"],
             "p_hi": p["p_hi"], "p_lo": p["p_lo"], "decisive_p": p["p_hi"], "sidak_family": sidak(p["p_hi"], nf),
             "sidak_program": sidak(p["p_hi"], npg), "n_family": nf, "n_program": npg, "ledger_family": lf, "registry_family": C.FAMILY,
             "holm": p["p_hi"], "prior": C.PRIOR[H_ID], "tier3a": False, "post_hoc": False, "tau_mult": res["tau_mult"],
             "corr_IS": res["corr_IS"], "perf_capped": pc, "perf_v11": pv}
        if ck == "IS":
            m["periods"] = {q: {"D": res["cells"][q]["D"], "lo": res["lines"][q]["lo"], "hi": res["lines"][q]["hi"]} for q in C.PERIODS}
            m["arms"] = {k: {"D": {q: v["cells"][q]["D"] for q in C.CELLS}, "reading_is": v["reading_is"], "tau_mult": v["tau_mult"]}
                         for k, v in res["arms"].items()}
            m["class_budget_IS"] = res["class_budget_IS"]
        note = (f"V11CAP {H_ID} {seg}: net Sharpe capped {c['sa']:.3f} vs V11 {c['sb']:.3f}, D {c['D']:+.3f} vs lines {ln['lo']:.3f} / {ln['hi']:.3f}; "
                f"p_hi {p['p_hi']:.3f}; vol {pc['ann_vol']:.3f} vs {pv['ann_vol']:.3f}, max DD {pc['max_dd']:.3f} vs {pv['max_dd']:.3f}")
        if ck == "IS":
            note += "; P1 / P2 / P3 D " + " / ".join(f"{res['cells'][q]['D']:+.3f}" for q in C.PERIODS)
        out.append(C.record(H_ID, seg, res["verdicts"][seg], m, note, data="data/research/v11cap/res.json"))
    b = pr["build"]
    out.append(C.record("D-V11CAP-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "registered": pr["registered"], "rb1": b["rb1"],
                         "rb1_hrp": b["rb1_hrp"], "rb1_v11vt": b["rb1_v11vt"], "ip1": pr["nulls"]["ip1"], "tier3a": False},
                        "V11CAP premise descriptive (placeholder verdict)", data="data/research/v11cap/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


def diary() -> None:
    d = json.loads((C.SCR / "diary.json").read_text(encoding="utf-8"))
    for kind, title, body in d:
        C.diary(kind, title, body, hyps=(H_ID,))
    C.log("[diary]", len(d))


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
