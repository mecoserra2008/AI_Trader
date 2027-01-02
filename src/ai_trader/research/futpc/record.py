"""FUTPC bookkeeping (added after the run; not frozen): the result rows via hypotheses.record (captured appends), and the
programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpc.record [rows|diary]
"""

from __future__ import annotations

import sys

from . import common as C

DATA = "data/research/futpc/res_pctsm.json, res_pctrend.json, res_multi.json, premise.json"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    a, b, mu, pr = (C.load(n) for n in ("res_pctsm.json", "res_pctrend.json", "res_multi.json", "premise.json"))
    nT, nP = mu["n_trials"]["TREND"], mu["n_trials"]["PROGRAM"]
    base = {"ledger_family": "TREND", "registry_family": C.FAM, "n_family": nT, "n_program": nP, "post_hoc": False, "tier3a": False}
    out = []
    h = "MEC-FUT-PCTSM"
    dp = mu["decisive_p"][h]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        cells = ("IS", "P1", "P2", "P3", "PRE") if ck == "IS" else ("HO",)
        m = dict(base, prior=C.PRIOR[h], decisive_p=a["p"][ck]["pos"], p_lo=a["p"][ck]["neg"], holm_block=mu["holm"][h],
                 sidak_family=sidak(dp, nT), sidak_program=sidak(dp, nP),
                 D={c: a["D"][c] for c in cells}, lines={c: a["lines"][c] for c in cells},
                 pc_avg={c: a["parts"][c]["pc_avg"] for c in cells}, mkt_avg={c: a["parts"][c]["mkt_avg"] for c in cells},
                 b_pc_by_slot={c: a["parts"][c]["b_pc_by_slot"] for c in cells}, per_family={c: a["per_family"][c] for c in cells})
        if ck == "IS":
            m.update({"rule": a["rule"], "naive_rule": a["naive_rule"],
                      "arms": {"k3_D": a["arms"]["k3"]["D"], "ward_D": a["arms"]["ward"]["D"],
                               "chained_literal_D": a["arms"]["chained_literal"]["D"],
                               "chained_aligned_D": a["arms"]["chained_aligned"]["D"]}})
        D = a["D"]
        note = (f"FUTPC {h} {seg}: D = PC-average - market-average 52-week sign-regressor slope "
                + (f"IS {D['IS']:+.4f} (PC {a['parts']['IS']['pc_avg']:+.4f} vs markets {a['parts']['IS']['mkt_avg']:+.4f}; lines "
                   f"{a['lines']['IS'][0]:+.3f} / {a['lines']['IS'][1]:+.3f}), P1 {D['P1']:+.4f}, P2 {D['P2']:+.4f}, P3 {D['P3']:+.4f} "
                   f"(P3 line {a['lines']['P3'][1]:+.3f}: random frames also beat the reversing markets), 2005-09 {D['PRE']:+.4f}; "
                   "no period above its line; k = 3, Ward clusters and the chains all inside the lines (the literal chain -0.018)"
                   if ck == "IS" else
                   f"HO {D['HO']:+.4f} vs lines {a['lines']['HO'][0]:+.3f} / {a['lines']['HO'][1]:+.3f} (26 weeks; descriptive in practice)"))
        out.append(C.record(h, seg, a["verdicts"][seg], m, note, data=DATA))
    h = "DIR-FUT-PCTREND"
    dp = mu["decisive_p"][h]
    S = b["sharpe"]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = dict(base, prior=C.PRIOR[h], decisive_p=b["p"][ck]["pos"], p_lo=b["p"][ck]["neg"], holm_block=mu["holm"][h],
                 sidak_family=sidak(dp, nT), sidak_program=sidak(dp, nP), sharpe=S[ck], sharpe_gross=b["arms"]["gross"][ck],
                 sharpe_cost2x=b["arms"]["cost2x"][ck], lo=b["lines"][ck][0], hi=b["lines"][ck][1], per_family=b["per_family"][ck])
        if ck == "IS":
            m.update({"periods": {q: {"sharpe": S[q], "lo": b["lines"][q][0], "hi": b["lines"][q][1]} for q in C.PER},
                      "pre_2005_09": S["PRE"], "corr_v11_daily_IS": b["arms"]["corr_v11_daily_IS"],
                      "blend_50_50": b["arms"]["blend_50_50_volmatched"], "k3": b["arms"]["k3"], "ann_vol_IS": b["arms"]["ann_vol_IS"],
                      "cost_per_year_IS": b["arms"]["cost_per_year_IS"], "turnover_per_year_IS": b["arms"]["turnover_per_year_IS"]})
        note = (f"FUTPC {h} {seg}: factor-trend book net Sharpe {S[ck]:+.3f} (gross {b['arms']['gross'][ck]:+.3f}, 2x costs "
                f"{b['arms']['cost2x'][ck]:+.3f}) vs lines {b['lines'][ck][0]:+.3f} / {b['lines'][ck][1]:+.3f}"
                + (f"; P1 {S['P1']:+.3f}, P2 {S['P2']:+.3f}, P3 {S['P3']:+.3f}, 2005-09 {S['PRE']:+.3f}; daily corr with V11 "
                   f"{b['arms']['corr_v11_daily_IS']:+.2f}; 50 / 50 vol-matched blend IS {b['arms']['blend_50_50_volmatched']['IS']:.3f} "
                   f"vs V11 {b['arms']['v11']['IS']:.3f}; k = 3 {b['arms']['k3']['IS']:+.3f}" if ck == "IS" else " (about 125 sessions)"))
        out.append(C.record(h, seg, b["verdicts"][seg], m, note, data=DATA))
    bd = pr["build"]
    out.append(C.record("D-FUTPC-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "prior": 0.5, "registry_family": C.FAM_D, "checks": pr["checks"], "all_pass": pr["all_pass"],
                         "rb1": bd["rb1"], "schedule": bd["schedule"], "stability": bd["stability"], "book": bd["book"],
                         "calib": pr["calib"], "books_held_out": pr["books"]["held_out"], "books_power": pr["books"]["power_vs_family_median"]},
                        "FUTPC premise (9ee9b51): 15 / 15 checks; RB-1 exact (V11U 0.5663, sha16 1392e4c88ee00ff1, V11 2010-26H1 0.379 / 12.55 %); "
                        "PC1-5 month-to-month abs cosine 0.992 / 0.987 / 0.943 / 0.920 / 0.938, variance shares 0.237 / 0.154 / 0.070 / 0.064 / "
                        "0.077; largest-loading signs flip a PC at 52 % of refits and the literal chained regressor agrees with the "
                        "current-loadings one in 65 % of weeks (construction fixed before registration); calibration false support 0.00; "
                        "PCTSM power 0.00-0.03; book families held-out 5 / 0 %", data="data/research/futpc/premise.json"))
    return out


def diary() -> list[dict]:
    a, b = C.load("res_pctsm.json"), C.load("res_pctrend.json")
    D, S = a["D"], b["sharpe"]
    ids = ("MEC-FUT-PCTSM", "DIR-FUT-PCTREND", "D-FUTPC-P")
    out = [C.diary(
        "result", "FUTPC results: factor trend is not stronger than market trend; the factor book does not earn",
        f"MEC-FUT-PCTSM inconclusive / inconclusive. D (PC average minus market average of the 52-week TSMOM slope) IS {D['IS']:+.4f} "
        f"(PC {a['parts']['IS']['pc_avg']:+.4f}, markets {a['parts']['IS']['mkt_avg']:+.4f}; lines {a['lines']['IS'][0]:+.3f} / "
        f"{a['lines']['IS'][1]:+.3f}), P1 {D['P1']:+.4f}, P2 {D['P2']:+.4f}, P3 {D['P3']:+.4f}, HO {D['HO']:+.3f}; no period above its "
        f"line. In P3 the markets reversed (mean slope {a['parts']['P3']['mkt_avg']:+.3f}) while PCs were flat, but random rotations did "
        f"the same (their q05 sat above the market average), so diversified portfolios escaped the reversal; nothing PC-specific. "
        f"DIR-FUT-PCTREND inconclusive / inconclusive: net Sharpe IS {S['IS']:+.3f} (gross {b['arms']['gross']['IS']:+.3f}; lines "
        f"{b['lines']['IS'][0]:+.3f} / {b['lines']['IS'][1]:+.3f}), P1 {S['P1']:+.3f}, P2 {S['P2']:+.3f}, P3 {S['P3']:+.3f}, HO "
        f"{S['HO']:+.3f}; corr with V11 {b['arms']['corr_v11_daily_IS']:+.2f}; a 50 / 50 blend lowers V11's IS Sharpe "
        f"({b['arms']['blend_50_50_volmatched']['IS']:.3f} vs {b['arms']['v11']['IS']:.3f}). Holm 1.0 / 1.0. Later reads on 2027 stay "
        "registered (read on or after 2028-01-15).", ids),
        C.diary(
        "decision", "FUTPC bearing (proposed; user decision; nothing applied)",
        "No factor-trend sleeve beside V11 and no PC signals in V11's design. PCA stays a risk / weighting tool (MACROPC, FRAGIL, "
        "V11HRP). The 2023-26 result (diversified portfolios did not share the markets' reversal) points at the XS half of V11 and "
        "at portfolio-level trend as a regime watch item, not a design input. The 2027 later reads run regardless.", ids),
        C.diary(
        "mistake", "FUTPC mistakes and fixes",
        "(1) One ungoverned interpreter call (bare python3 to read a JSON file) was refused by the permission system before it ran; "
        "the value was read with grep. (2) The ideation's literal chained PC series (largest-loading signs) would have flipped a PC at "
        "52 % of refits; caught in the premise and replaced by the sign-invariant current-loadings statistic before registration (the "
        f"literal chain gives IS D {a['arms']['chained_literal']['D']['IS']:+.3f}, a spurious 'PCs trend less'). (3) A max-drawdown "
        "arm line in the frozen run.py used a pandas method on a numpy array and crashed after MEC-FUT-PCTSM had finished; the "
        "one-line arm fix (np.maximum.accumulate) was made after the freeze, disclosed, and touches no statistic, family or rule; "
        "DIR-FUT-PCTREND was rerun with the same seed. (4) The premise's first stability metric counted persistent slot/rank "
        "mismatch as 'order swaps' (95 %); a rank-change event count (13.6 %) was added before the premise commit.", ids)]
    return out


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["rows"]):
        print({"rows": rows, "diary": diary}[s]())
