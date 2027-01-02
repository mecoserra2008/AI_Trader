"""REALRT bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends),
and the programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.realrt.record rows diary
"""

from __future__ import annotations

import sys

from scipy.stats import norm

from . import common as C

PRIOR = {"TRT-V11-RRBETA-XREG": 0.150}
HID = "TRT-V11-RRBETA-XREG"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    npg = C.n_trials("PROGRAM")
    lf = C.ledger_family(C.FAM_V11)
    nf = C.n_trials(lf)
    out = []
    c, A = res["cells"], res["arms"]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        x = c[ck]
        p = max(x["p_hi"], 1.0 / (C.N_BOOT + 1))
        z_w = x["b"] / (x["hi"] / norm.ppf(C.QHI))
        p_z = float(1.0 - norm.cdf(z_w))
        m = {"b": x["b"], "lo": x["lo"], "hi": x["hi"], "per_family": x["per_family"], "p_hi": x["p_hi"], "p_lo": x["p_lo"],
             "decisive_p": p, "z_widest_approx": z_w, "p_widest_normal_approx": p_z, "hac_t_diagnostic": x["hac_t"],
             "coef_controls_es_t10yie": x["coef_controls"], "r2": x["r2"], "n_weeks": x["n"],
             "sidak_family": sidak(p, nf), "sidak_program": sidak(p, npg), "n_family": nf, "n_program": npg, "ledger_family": lf,
             "registry_family": C.FAM_V11, "prior": PRIOR[HID], "tier3a": False, "post_hoc": False, "holm_IS": res["holm_IS"][HID],
             "sd_IS": res["sd_IS"]}
        if ck == "IS":
            m["periods"] = {q: {k: c[q][k] for k in ("n", "b", "lo", "hi", "p_hi", "hac_t")} for q in C.PERIODS}
            m["arms"] = A
            note = (f"REALRT {HID} {seg}: b = DFII10 coefficient (per real-rate sd; V11 vol-standardised weekly return; ES and T10YIE "
                    f"controls; previous-US-close changes) {x['b']:+.3f} vs widest lines {x['lo']:+.3f} / {x['hi']:+.3f} (p_hi {x['p_hi']:.3f}; "
                    f"HAC t {x['hac_t']:.2f}); P1 {c['P1']['b']:+.3f}, P2 {c['P2']['b']:+.3f}, P3 {c['P3']['b']:+.3f} (2 of 3 > 0 but pooled "
                    f"below the line); P3 split 2019-20 {A['P3a_2019_20']['b']:+.3f} / 2021-26H1 {A['P3b_2021_26H1']['b']:+.3f}; ex-2022 "
                    f"{A['ex_2022']['b']:+.3f}; ex-2008 {A['ex_2008']['b']:+.3f} (arm; above its line {A['ex_2008']['hi']:+.3f}, no verdict weight); "
                    f"Friday close {A['fri_close']['IS']['b']:+.3f}; DGS10 {A['dgs10_es']['IS']['b']:+.3f}; Bond class {A['class']['Bond']['IS']['b']:+.3f} "
                    f"(P1 {A['class']['Bond']['P1']['b']:+.3f} / P2 {A['class']['Bond']['P2']['b']:+.3f} / P3 {A['class']['Bond']['P3']['b']:+.3f}); "
                    f"rolling 156-week median {A['rolling_156w']['q50']:+.3f} ({100 * A['rolling_156w']['share_pos']:.0f} % positive); placebo "
                    f"splits p(sd >= real) {A['placebo_splits']['p_sd_ge_real']:.2f}; crypto sleeve 2021-26 {A['sleeves_2021_26']['crypto']['b']:+.3f}")
        else:
            note = (f"REALRT {HID} {seg}: b {x['b']:+.3f} vs lines {x['lo']:+.3f} / {x['hi']:+.3f} on 23 weeks (p_hi {x['p_hi']:.3f}; r2 "
                    f"{x['r2']:.2f}; Friday close {A['fri_close']['HO']['b']:+.3f}); above hi_HO but the IS verdict is not support, so "
                    f"inconclusive by the registered rule; HO power 0.06 (premise); later read TRT-V11-RRBETA-XREG-L data-failed unless "
                    f"DFII10 / T10YIE are refreshed (user)")
        out.append(C.record(HID, seg, res["verdicts"][seg], m, note, data="data/research/realrt/res.json"))
    b = pr["build"]
    out.append(C.record("D-RRT-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "rb1_macrodec": b["rb1_macrodec"],
                         "class_split_seen": b["class_split_seen"], "counts": b["counts"], "design": b["design"],
                         "false_rates": pr["nulls"]["false_rates"], "power": pr["nulls"]["power"], "power_haircut": pr["nulls"]["power_haircut"],
                         "ho_power": pr["nulls"]["ho_power"], "tier3a": False},
                        "REALRT premise descriptive (placeholder verdict)", data="data/research/realrt/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


HYPS = ("TRT-V11-RRBETA-XREG",)
DIARY = (
    ("result", "REALRT results: V11's real-rate loading is a 2021-26 episode, not a trait across regimes",
     "TRT-V11-RRBETA-XREG inconclusive / inconclusive (premise d7f3ac6, registered 4225974, ledger ad10364 before the run). b = the "
     "DFII10 coefficient in V11's vol-standardised weekly return on the previous-US-close real-yield change with ES and T10YIE controls "
     "(per real-rate sd of 11.3 bp): +0.071 pooled 2005-26H1 vs widest lines -0.100 / +0.099 (four families; p_hi 0.08; HAC t 1.51); "
     "P1 2005-09 +0.012, P2 2010-18 -0.012, P3 2019-26H1 +0.137 (2019-20 -0.123, 2021-26H1 +0.177). Ex-2022 +0.036; rolling 156-week b "
     "median 0.00 with 50 % of windows positive; period dispersion typical of matched placebo splits (p 0.59). MACRODEC's +0.235 (reproduced "
     "exactly) is the 2021-26 bond-trend exposure; across 2005-20 the book's loading is zero within noise. Arms (no weight): Friday-close "
     "change +0.096 (line +0.103); DGS10 +0.074; T10YIE +0.029; Bond class +0.103 (P1 -0.06, P2 +0.13, P3 +0.12), offset in P2 by "
     "Equity -0.15 and Metals -0.09; OilGas -0.23 in P3; ex-2008 +0.122 above its line (2008's TIPS-illiquidity spike pulls b down; post hoc, "
     "no weight). HO (H2 2026, 23 weeks) +0.661 vs -0.450 / +0.581 with r2 0.57: the 2021-26 episode is still on, strongly. Crypto sleeve "
     "2021-26 -0.018 (t -0.27): no offset to the futures sleeve's loading. Report research/reports/realrt_2027-01-02.md."),
    ("decision", "REALRT bearing (proposed; user decision): name V11's real-rate exposure as current, not standing",
     "Nothing is applied. Proposed: (1) the desk's regime line names V11's real-rate loading as a current-regime exposure (2021-26 and "
     "H2 2026 strongly positive: V11 gains when real yields rise, through short bond-trend positions), not a standing trait (zero in "
     "2005-20); re-read it from the rolling 156-week b rather than assuming it; (2) Book v1c's stress input: while the episode lasts, a "
     "real-yield fall (a duration rally) is a joint drawdown scenario for the futures sleeve, and the crypto sleeve does not offset it "
     "(its loading is about zero), so a falling-real-rate shock belongs in the stress set; (3) no V11 change. The later read "
     "TRT-V11-RRBETA-XREG-L needs the user's FRED refresh (gap 3)."),
    ("mistake", "REALRT mistakes: two ungoverned interpreter calls refused, one premise crash, one commit-helper refusal",
     "(1) Twice I put an ungoverned interpreter call in a shell batch (a bare python3 -c 1 while reading governor.jsonl, and a .venv "
     "python -c 1 while reading premise_build.json); the permission system refused both and I did not retry them another way. Both "
     "breached the programme's governor rule; nothing ran. (2) The premise build first crashed on a .to_numpy() of a numpy mask in the "
     "point-in-time check; fixed before any outcome. (3) My commit helper's CR check refused the registry built from origin's blob (origin "
     "holds 23,189 CRLF lines); I checked only my appended block (0 CR) and verified origin's bytes as a byte-identical prefix."),
)


def diary() -> None:
    for kind, title, body in DIARY:
        C.diary(kind, title, body, hyps=HYPS)
    C.log("[diary]", len(DIARY))


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
