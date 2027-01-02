"""V11SIG bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends),
and the programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11sig.record [rows|diary]
"""

from __future__ import annotations

import sys

from . import common as C

PRIOR = {"MEC-V11-RESPCURVE": 0.233, "OSA-V11-RESPML": 0.020}


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    npg = C.n_trials("PROGRAM")
    lf = C.ledger_family(C.FAM_V11)
    nf = C.n_trials(lf)
    out = []
    cv, ml = res["curve"], res["respml"]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        p = cv["p"][ck]
        ln = cv["lines"][ck]
        m = {"D": cv["D"][ck], "bins": cv["bins"][ck], "lo": ln["lo"], "hi": ln["hi"], "fixed_lo": ln["fixed_lo"], "fixed_hi": ln["fixed_hi"],
             "weekboot_lo": ln["weekboot_lo"], "weekboot_hi": ln["weekboot_hi"], "mktboot_lo": ln["mktboot_lo"], "mktboot_hi": ln["mktboot_hi"],
             "p_lo": p["p_lo"], "p_hi": p["p_hi"], "decisive_p": p["p_lo"], "sidak_family": sidak(p["p_lo"], nf), "sidak_program": sidak(p["p_lo"], npg),
             "n_family": nf, "n_program": npg, "ledger_family": lf, "registry_family": C.FAM_V11, "prior": PRIOR["MEC-V11-RESPCURVE"],
             "tier3a": False, "post_hoc": False, "holm_IS": res["holm_IS"]["MEC-V11-RESPCURVE"]}
        if ck == "IS":
            m["periods"] = {q: {"D": cv["D"][q], "lo": cv["lines"][q]["lo"], "hi": cv["lines"][q]["hi"]} for q in C.PERIODS}
            a = cv["arms"]
            m["arms"] = {"shape_IS": a["shape"]["IS"], "quadratic_t_c": a["quadratic_week_clustered"]["t"][2], "by_class_D": {k: v["D"] for k, v in a["by_class"].items()},
                         "h4": a["h4"], "winsorised": a["winsorised_1_99"], "ex_2014_2022": a["ex_2014_2022_IS"],
                         "loyo": {"min": a["leave_one_year_out_IS"]["min"], "max": a["leave_one_year_out_IS"]["max"]},
                         "vol_gated": a["vol_gated_forecast"], "demeaned_z": a["demeaned_z"], "het": a["heteroskedasticity_by_bin_IS"],
                         "resid_ac": a["residual_autocorr_IS"]}
        b = cv["bins"][ck]
        note = (f"V11SIG MEC-V11-RESPCURVE {seg}: r per unit [0,5) {b['[0,5)']['r']:+.5f}, [5,10) {b['[5,10)']['r']:+.5f}, [10,15) {b['[10,15)']['r']:+.5f}, "
                f"[15,20] {b['[15,20]']['r']:+.5f}; D {cv['D'][ck]:+.5f} vs lines {ln['lo']:+.5f} / {ln['hi']:+.5f}; p_lo {p['p_lo']:.3f}, p_hi {p['p_hi']:.3f}"
                + (f"; P1 {cv['D']['P1']:+.5f}, P2 {cv['D']['P2']:+.5f}, P3 {cv['D']['P3']:+.5f}" if ck == "IS" else ""))
        out.append(C.record("MEC-V11-RESPCURVE", seg, cv["verdicts"][seg], m, note, data="data/research/v11sig/res.json"))
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        p = ml["p"][ck]
        ln = ml["lines"][ck]
        m = {"dMSE": ml["dmse"][ck], "lo": ln["lo"], "hi": ln["hi"], "mse": ml["mse"][ck], "p_lo": p["p_lo"], "p_hi": p["p_hi"], "decisive_p": p["p_lo"],
             "sidak_family": sidak(p["p_lo"], nf), "sidak_program": sidak(p["p_lo"], npg), "n_family": nf, "n_program": npg, "ledger_family": lf,
             "registry_family": C.FAM_V11, "prior": PRIOR["OSA-V11-RESPML"], "tier3a": False, "post_hoc": False, "holm_IS": res["holm_IS"]["OSA-V11-RESPML"],
             "choice": {k: v.get("best", "skipped") for k, v in ml["choice"].items()}}
        if ck == "IS":
            m["periods"] = {q: ml["dmse"][q] for q in C.PERIODS}
            m["checks"] = {"calibration_IS": ml["calibration_IS"], "bare_weekly_nw_t": ml["bare_weekly_nw_t"], "mlp_seed_mse": ml["mlp_seed_mse_2026_inner"],
                           "perm_importance": ml["perm_importance_2026_inner"], "vif": ml["vif"]}
        note = (f"V11SIG OSA-V11-RESPML {seg}: dMSE (best - linear) {ml['dmse'][ck]:+.6f} vs lines {ln['lo']:+.6f} / {ln['hi']:+.6f}; MSE best "
                f"{ml['mse'][ck]['best']:.5f}, linear {ml['mse'][ck]['linear']:.5f}, zero {ml['mse'][ck]['zero']:.5f}; p_lo {p['p_lo']:.3f}")
        out.append(C.record("OSA-V11-RESPML", seg, ml["verdicts"][seg], m, note, data="data/research/v11sig/res.json"))
    b = pr["build"]
    out.append(C.record("D-V11SIG-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "counts_IS": b["counts"]["IS"],
                         "lines_curve": pr["nulls"]["lines"], "lines_ml": {c: {"lo": v["lo"], "hi": v["hi"]} for c, v in pr["ml"]["lines"].items()},
                         "power_haircut": pr["power_haircut"], "tier3a": False},
                        "V11SIG premise descriptive (placeholder verdict)", data="data/research/v11sig/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


DIARY = (
    ("result", "V11SIG results: V11's response per unit of forecast is flat-to-concave in point estimate, not beyond the lines",
     "MEC-V11-RESPCURVE and OSA-V11-RESPML both inconclusive / inconclusive (premise 1cbf477, registered affe1e7, ledger 0e89613 before "
     "the run; run frozen at the premise commit). On 36,796 IS market-weeks the forecast-signed next-week z per unit of |SIGNAL| is "
     "-0.0065 / +0.0028 / +0.0010 / +0.0002 in the [0,5) / [5,10) / [10,15) / [15,20] bins: D = -0.0027 vs lines -0.0043 / +0.0035 "
     "(p_lo 0.19); P1 +0.0022 (convex), P2 -0.0123, P3 -0.0038; HO +0.0136 (lines +-0.024). Leave-one-year-out D stays between -0.0036 "
     "and -0.0014; the linear-plus-cap fit picks c 10 pooled but 20 / 5 / 5 by period; quadratic week-clustered t -2.0 (diagnostic). With z "
     "demeaned by each market's trailing mean target, D is +0.0005: the pooled concavity is mostly the drift x persistent-forecast part "
     "the premise flagged. The per-market-week information is tiny: linear slope 0.0006 per unit, and a zero forecast has lower MSE "
     "(0.98214) than the linear one (0.98248); the flexible pipeline (isotonic chosen at 12 of 16 IS origins) is worse still (dMSE +0.0018 "
     "vs lines -0.0006 / +0.0024). Report research/reports/v11sig_2027-01-02.md."),
    ("decision", "V11SIG bearing (proposed; user decision): keep V11's linear forecast and its cap at 20",
     "Nothing is applied. Proposed: no forecast compression, no lower cap and no model-based scalar for V11 inside Book v1c. The top bin "
     "earns about nothing per unit in point estimate, but the shape is not established (inside the lines, convex in P1, gone once drift "
     "is removed), so changing the cap would fit noise. V11's edge is a book-level diversification effect of a very small per-market "
     "signal, and no flexible model extracts more from its speed parts and state. Two leads, both post hoc and untested: the weak-forecast "
     "bin [0,5) loses (-0.017 signed z on 9,277 market-weeks), i.e. a dead zone; and the class split (Metals -0.009, Equity -0.006 vs Ags "
     "+0.004). MEC-V11-RESPCURVE-L and OSA-V11-RESPML-L read calendar 2027 on or after 2028-01-15."),
    ("mistake", "V11SIG mistakes: a date-unit bug, the registry's mixed line endings, three ungoverned calls and a chained push",
     "(1) The first premise build compared microsecond timestamps with nanosecond bounds, so IS also held the HO weeks (885 weeks); caught "
     "by the week count against V11VT's 861, fixed and rerun before anything was committed. (2) The first ML null run crashed on "
     "common-shift worlds with no early training rows; the pipeline now skips an origin with < 2,000 inner-train or < 500 inner-validation "
     "rows (in every world and in the run; the real run skipped the 2010 origin by that rule, so the ML IS pool is 2011-26H1). (3) My "
     "commit helper stripped CRs from every file; research/hypotheses.yaml has 23,189 CRLF lines, so the first registration candidate "
     "rewrote the whole file: gitguard's append-only check refused it, nothing was pushed, and shared files are now passed through byte "
     "for byte. (4) Three calls outside `governor run`: `governor.py status`, a stray `.venv python --version`, and a `python3` one-liner "
     "(refused by the harness). (5) One ledger push command was chained so that it would have pushed even if gitguard failed; the "
     "harness refused it, and the commit was rebuilt, guarded and pushed as a separate verified step. (6) A sign-family-dependent rule "
     "and a shift-only ML line were miscalibrated in the premise (12.9 % / 12.5 %); both were fixed before registration."),
)


def diary() -> None:
    for kind, title, body in DIARY:
        C.diary(kind, title, body, hyps=("MEC-V11-RESPCURVE", "OSA-V11-RESPML"))
    C.log("[diary]", len(DIARY))


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
