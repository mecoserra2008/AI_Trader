"""MACRODEC bookkeeping (added after the run; not frozen): multiplicity, the result rows via hypotheses.record (captured
appends) and the programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.macrodec.record rows diary
"""

from __future__ import annotations

import sys

from . import common as C


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    npg = C.n_trials("PROGRAM")
    out = []
    sm, tl = res["smile"], res["tail"]
    nl = pr["nulls"]
    # ---------------------------------------------------------------- MEC-V11-SMILE
    lf = C.ledger_family(C.FAM_SMILE)
    nf = C.n_trials(lf)
    base = {"c_IS": sm["c_IS"], "a_IS": sm["a_IS"], "b_IS": sm["b_IS"], "c_periods": sm["c_periods"], "n_periods": sm["n_periods"],
            "n_months_IS": sm["n_IS"], "lo": sm["lines"]["lo"], "hi": sm["lines"]["hi"], "lines": sm["lines"], "period_lines": sm["period_lines"],
            "p_hi": sm["p_hi"], "p_lo": sm["p_lo"], "decisive_p": sm["p_hi"], "holm": res["holm"]["MEC-V11-SMILE"],
            "sidak_family": sidak(sm["p_hi"], nf), "sidak_program": sidak(sm["p_hi"], npg), "n_family": nf, "n_program": npg,
            "ledger_family": lf, "registry_family": C.FAM_SMILE, "hac_t_c_diag": sm["hac_t_c"], "prior": C.PRIOR["MEC-V11-SMILE"],
            "power_haircut": nl["smile"]["power"], "tier3a": False, "post_hoc": False, "premise_fix": "lines q05/q95 -> q02.5/q97.5"}
    m_is = dict(base, arms=sm["arms"])
    note = (f"MACRODEC MEC-V11-SMILE llm_in_sample: c {sm['c_IS']:+.3f} vs lines {sm['lines']['lo']:+.3f} / {sm['lines']['hi']:+.3f} (p_hi "
            f"{sm['p_hi']:.2f}); periods E05 / P1 / P23 {sm['c_periods']['E05']:+.3f} / {sm['c_periods']['P1']:+.3f} / {sm['c_periods']['P23']:+.3f}; "
            f"ex-2008 {sm['arms']['era_drop']['ex2008']:+.3f}; b_up {sm['arms']['updown']['b_up']:+.3f} vs b_down {sm['arms']['updown']['b_down']:+.3f}; "
            f"residual variance rises with |e| (Breusch-Pagan p {sm['arms']['assumptions']['breusch_pagan_p']:.4f})")
    out.append(C.record("MEC-V11-SMILE", "llm_in_sample", res["verdicts"]["MEC-V11-SMILE"]["llm_in_sample"], m_is, note,
                        data="data/research/macrodec/res.json"))
    m_ho = dict(base, HO=sm["HO"], descriptive=True, ip1=nl["smile"]["ip1"])
    out.append(C.record("MEC-V11-SMILE", "clean_holdout", "inconclusive", m_ho,
                        f"MACRODEC MEC-V11-SMILE clean_holdout: descriptive by design (6 months; c {sm['HO']['c']:+.3f} on 3 parameters); HO power 0; later read MEC-V11-SMILE-L",
                        data="data/research/macrodec/res.json"))
    # ---------------------------------------------------------------- MEC-V1C-MACROTAIL
    lf = C.ledger_family(C.FAM_TAIL)
    nf = C.n_trials(lf)
    base = {"gap_IS": tl["gap_IS"], "corr_shock": tl["corr_shock"], "corr_other": tl["corr_other"], "corr_all": tl["corr_all"],
            "n_weeks_IS": tl["n_IS"], "n_shock_IS": tl["n_shock"], "lo": tl["lines"]["lo"], "hi": tl["lines"]["hi"], "lines": tl["lines"],
            "p_hi": tl["p_hi"], "p_lo": tl["p_lo"], "decisive_p": tl["p_hi"], "holm": res["holm"]["MEC-V1C-MACROTAIL"],
            "sidak_family": sidak(tl["p_hi"], nf), "sidak_program": sidak(tl["p_hi"], npg), "n_family": nf, "n_program": npg,
            "ledger_family": lf, "registry_family": C.FAM_TAIL, "sides": tl["sides"], "forbes_rigobon": tl["forbes_rigobon"],
            "prior": C.PRIOR["MEC-V1C-MACROTAIL"], "power_haircut": nl["tail"]["power"], "tier3a": False, "post_hoc": False,
            "premise_fix": "lines q05/q95 -> q02.5/q97.5"}
    note = (f"MACRODEC MEC-V1C-MACROTAIL llm_in_sample: gap {tl['gap_IS']:+.3f} (corr shock {tl['corr_shock']:+.3f} vs other "
            f"{tl['corr_other']:+.3f}; 56 of 278 weeks) vs lines {tl['lines']['lo']:+.3f} / {tl['lines']['hi']:+.3f}; vol-matched placebo median "
            f"{tl['lines']['placebo_q50']:+.3f}, q97.5 {tl['lines']['placebo_q975']:+.3f}; p_hi {tl['p_hi']:.3f}; risk-on decile corr "
            f"{tl['sides']['corr_top_decile']:+.3f} vs risk-off {tl['sides']['corr_bottom_decile']:+.3f}; DCC-t a ~ 0 (constant correlation)")
    out.append(C.record("MEC-V1C-MACROTAIL", "llm_in_sample", res["verdicts"]["MEC-V1C-MACROTAIL"]["llm_in_sample"], dict(base, arms=tl["arms"]),
                        note, data="data/research/macrodec/res.json"))
    out.append(C.record("MEC-V1C-MACROTAIL", "clean_holdout", "inconclusive", dict(base, HO=tl["HO"], descriptive=True, ip1=nl["tail"]["ip1"]),
                        f"MACRODEC MEC-V1C-MACROTAIL clean_holdout: descriptive by design (23 weeks, 3 shock weeks; corr all {tl['HO']['corr_all']:+.3f}); HO power 0.04; later read MEC-V1C-MACROTAIL-L",
                        data="data/research/macrodec/res.json"))
    # ---------------------------------------------------------------- descriptive premise ids
    b = pr["build"]
    out.append(C.record("D-SMILE-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "rb1_v1c": b["rb1_v1c"],
                         "smile_counts": b["smile_counts"], "tail_counts": b["tail_counts"], "registered": pr["registered"],
                         "rule_false_rates": {"smile": nl["smile"]["rule_false_rates"], "tail": nl["tail"]["rule_false_rates"]},
                         "power": {"smile": nl["smile"]["power"], "tail": nl["tail"]["power"]}, "tier3a": False},
                        "MACRODEC premise descriptive (placeholder verdict); RB-1 exact; q05 -> q02.5 line fix disclosed",
                        data="data/research/macrodec/premise.json"))
    out.append(C.record("D-BOOK-MACROEXPO", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "factor": {k: b["factor"][k] for k in ("k", "silhouette", "clusters", "vif", "cond")},
                         "factor_2021_fit": b["factor_2021_fit"], "macroexpo": b["macroexpo"], "stationarity": b["stationarity"],
                         "kpss_rejects_5pct": b.get("kpss_rejects_5pct"), "tier3a": False},
                        "MACRODEC D-BOOK-MACROEXPO descriptive (placeholder verdict): futures sleeve +0.235 (t 2.9) on the real-rates PC, crypto ~0",
                        data="data/research/macrodec/premise_build.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


DIARY = [
    ("result", "MACRODEC results: V11 shows no trend smile in its monthly mean (c +0.027, inside -0.133 / +0.110); v1c sleeves' shock-week tie +0.20 inside +-0.44",
     "Registered 83dd64b (premise 375138c). MEC-V11-SMILE inconclusive: pooled c +0.027 (p 0.31); E05 +0.625 carried by 2008 "
     "(pooled ex-2008 +0.003), P1 +0.013, P23 -0.015. What V11 does carry is a variance smile: residual variance rises with |e| "
     "(Breusch-Pagan p 0.0006, top-decile variance about 2x the median) and b_up +0.12 vs b_down -0.09 (CI +-0.47). "
     "MEC-V1C-MACROTAIL inconclusive: corr shock +0.163 vs other -0.041, gap +0.204 against lines -0.451 / +0.439; vol-matched "
     "placebos alone put the mechanical rise at a median of +0.063; the rise sits in risk-on weeks (+0.23) not crashes (+0.02); "
     "DCC-t finds no time variation (a ~ 0). Both HO reads descriptive; later reads MEC-V11-SMILE-L and MEC-V1C-MACROTAIL-L."),
    ("mistake", "MACRODEC premise: q05 / q95 lines were miscalibrated for both rules; fixed to q02.5 / q97.5 before registration",
     "The premise's rule simulation found the smile rule falsely supporting in 5.7 % of held-out shifted-pairing worlds and the "
     "tail rule falsely contradicting in 6.0 % of Student-t worlds with lines at the widest q05 / q95 (the in-family line plus the "
     "run-time bootstrap). All lines moved to q02.5 / q97.5 and the simulation was rerun (<= 3.5 %). Also: the ideation's tail power "
     "(0.15) was optimistic; the premise measured 0.00-0.03 after the haircut, so the tail id's modal outcome was inconclusive by design."),
    ("decision", "MACRODEC bearing (user's call, nothing applied): judge v1c's futures sleeve on its stand-alone Sharpe, not on crisis convexity",
     "No mean smile in 2010-26 (P1 +0.013, P23 -0.015); the 2005-09 convexity is 2008. Crisis alpha cannot be assumed for the "
     "sleeve's risk budget. The sleeves' correlation does not measurably rise in macro-shock weeks beyond vol-matched placebos, so "
     "v1c's average correlation (+0.02) stays a fair budget input; the one systematic exposure found is the futures sleeve's loading "
     "on real-rate changes (+0.235, t 2.9)."),
]


def diary() -> None:
    for kind, title, body in DIARY:
        C.diary(kind, title, body, hyps=("MEC-V11-SMILE", "MEC-V1C-MACROTAIL"))
    C.log("[diary]", len(DIARY))


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
