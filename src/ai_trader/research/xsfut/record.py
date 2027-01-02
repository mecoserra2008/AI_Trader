"""XSFUT bookkeeping (added after the run; not frozen): the result rows via hypotheses.record (captured appends) and the
programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xsfut.record rows diary
"""

from __future__ import annotations

import json
import sys

from . import common as C

DIARY_PATH = C.OUT / "diary_entries.json"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    x, s, t, mu, pr = (C.load(n) for n in ("res_xs.json", "res_sleeve.json", "res_tilt.json", "res_multi.json", "premise.json"))
    lf = C.ledger_family(C.FAM)
    nf, npg = mu["n_trials"]["TREND"], mu["n_trials"]["PROGRAM"]
    out = []
    pw = pr["power"]
    # ---------------------------------------------------------------- MEC-FUT-XS121-CLS
    p = x["rule"]["decisive_p"]
    base = {"b": x["b"], "lines": x["lines"], "p": x["p"], "decisive_p": p, "holm": mu["holm"]["MEC-FUT-XS121-CLS"],
            "sidak_family": sidak(p, nf), "sidak_program": sidak(p, npg), "n_family": nf, "n_program": npg, "ledger_family": lf,
            "registry_family": C.FAM, "prior": C.PRIOR["MEC-FUT-XS121-CLS"], "diag_t": {c: {k: x["diag"][c][k] for k in ("t_ols", "t_dk", "t_mkt")} for c in x["diag"]},
            "used_market_weeks": x["used_market_weeks"], "power_rule_x05": {k: v["rule_support_haircut"] for k, v in pw.items() if k.startswith("level")},
            "tier3a": False, "post_hoc": False}
    note = (f"XSFUT MEC-FUT-XS121-CLS llm_in_sample: within-class 12-1 rank slope 2005-09 {x['b']['PRE']:+.4f} (lines {x['lines']['PRE'][0]:+.4f} / "
            f"{x['lines']['PRE'][1]:+.4f}), IS {x['b']['IS']:+.4f} (lines {x['lines']['IS'][0]:+.4f} / {x['lines']['IS'][1]:+.4f}); ex-2008 "
            f"{x['b']['PRE_X08']:+.4f}; P1 / P2 / P3 {x['b']['P1']:+.4f} / {x['b']['P2']:+.4f} / {x['b']['P3']:+.4f}; decisive p {p:.3f}")
    out.append(C.record("MEC-FUT-XS121-CLS", "llm_in_sample", x["verdicts"]["llm_in_sample"], dict(base, arms=x["arms"]), note,
                        data="data/research/xsfut/res_xs.json"))
    out.append(C.record("MEC-FUT-XS121-CLS", "clean_holdout", x["verdicts"]["clean_holdout"], dict(base, HO=x["b"]["HO"], HO_lines=x["lines"]["HO"]),
                        f"XSFUT MEC-FUT-XS121-CLS clean_holdout (25 weeks): b {x['b']['HO']:+.4f} vs lines {x['lines']['HO'][0]:+.4f} / {x['lines']['HO'][1]:+.4f}; "
                        "premise HO power <= 0.03 (x 0.5); later read MEC-FUT-XS121-CLS-L", data="data/research/xsfut/res_xs.json"))
    # ---------------------------------------------------------------- DIR-FUT-XSSLV
    p = s["rule"]["decisive_p"]
    base = {"sharpe": s["sharpe"], "sharpe_gross": s["sharpe_gross"], "sharpe_cost2x": s["sharpe_cost2x"], "sharpe_monthly": s["sharpe_monthly"],
            "lines": s["lines"], "p": s["p"], "decisive_p": p, "holm": mu["holm"]["DIR-FUT-XSSLV"], "sidak_family": sidak(p, nf),
            "sidak_program": sidak(p, npg), "n_family": nf, "n_program": npg, "ledger_family": lf, "registry_family": C.FAM,
            "prior": C.PRIOR["DIR-FUT-XSSLV"], "corr_v11_weekly": s["corr_v11_weekly"], "blend": s["blend"], "ann_vol_ISS": s["ann_vol_ISS"],
            "cost_per_year_ISS": s["cost_per_year_ISS"], "tier3a": False, "post_hoc": False,
            "premise_fix": "sleeve families raw + centred (raw-only lines miscalibrated: 6 % / 19 %)"}
    note = (f"XSFUT DIR-FUT-XSSLV llm_in_sample (2005-26H1): net weekly Sharpe {s['sharpe']['ISS']:+.3f} vs lines {s['lines']['ISS'][0]:+.3f} / "
            f"{s['lines']['ISS'][1]:+.3f} (gross {s['sharpe_gross']['ISS']:+.3f}); E05 / P1 / P2 / P3 {s['sharpe']['E05']:+.3f} / {s['sharpe']['P1']:+.3f} / "
            f"{s['sharpe']['P2']:+.3f} / {s['sharpe']['P3']:+.3f}; ex-2008 {s['sharpe']['ISS_X08']:+.3f}; corr with V11 {s['corr_v11_weekly']['ISS']:+.2f}; "
            f"costs {100 * s['cost_per_year_ISS']:.1f} % NAV a year")
    out.append(C.record("DIR-FUT-XSSLV", "llm_in_sample", s["verdicts"]["llm_in_sample"], base, note, data="data/research/xsfut/res_sleeve.json"))
    out.append(C.record("DIR-FUT-XSSLV", "clean_holdout", s["verdicts"]["clean_holdout"], dict(base, HO=s["sharpe"]["HO"]),
                        f"XSFUT DIR-FUT-XSSLV clean_holdout (26 weeks): net Sharpe {s['sharpe']['HO']:+.3f} vs lines {s['lines']['HO'][0]:+.3f} / "
                        f"{s['lines']['HO'][1]:+.3f}; premise HO power 0; later read DIR-FUT-XSSLV-L", data="data/research/xsfut/res_sleeve.json"))
    # ---------------------------------------------------------------- OVL-V11-XSTILT
    p = t["rule"]["decisive_p"]
    base = {"D": t["D"], "lines": {c: {k: t["lines"][c][k] for k in ("lo", "hi")} for c in t["lines"]}, "p": t["p"], "perf": t["perf"],
            "D_cost2x_IS": t["D_cost2x_IS"], "D_2005_09_arm": t["D_2005_09_arm"], "decisive_p": p, "holm": mu["holm"]["OVL-V11-XSTILT"],
            "sidak_family": sidak(p, nf), "sidak_program": sidak(p, npg), "n_family": nf, "n_program": npg, "ledger_family": lf,
            "registry_family": C.FAM, "prior": C.PRIOR["OVL-V11-XSTILT"], "tier3a": False, "post_hoc": False, "seen_neighbour": True,
            "premise_fix": "turnover-matched random-reweight family (XS share 0.75 +- 0.25, centred) added"}
    note = (f"XSFUT OVL-V11-XSTILT llm_in_sample (seen neighbour via the premise turnover-matched family, median +0.086): D = SR(XS 0.75) - SR(V11) {t['D']['IS']:+.3f} (tilt {t['perf']['IS']['tilt']:.3f} vs V11 "
            f"{t['perf']['IS']['v11']:.3f}) vs lines {t['lines']['IS']['lo']:+.3f} / {t['lines']['IS']['hi']:+.3f}; P1 / P2 / P3 {t['D']['P1']:+.3f} / "
            f"{t['D']['P2']:+.3f} / {t['D']['P3']:+.3f}; 2x costs {t['D_cost2x_IS']:+.3f}; corr {t['perf']['IS']['corr']:.3f}")
    out.append(C.record("OVL-V11-XSTILT", "llm_in_sample", t["verdicts"]["llm_in_sample"], base, note, data="data/research/xsfut/res_tilt.json"))
    out.append(C.record("OVL-V11-XSTILT", "clean_holdout", t["verdicts"]["clean_holdout"], dict(base, HO=t["D"]["HO"]),
                        f"XSFUT OVL-V11-XSTILT clean_holdout (2026-07 .. 12-22): D {t['D']['HO']:+.3f} vs lines {t['lines']['HO']['lo']:+.3f} / "
                        f"{t['lines']['HO']['hi']:+.3f}; seen neighbour (turnover-matched family HO median -0.38); premise HO power 0.03-0.14; later read OVL-V11-XSTILT-L", data="data/research/xsfut/res_tilt.json"))
    # ---------------------------------------------------------------- descriptive premise id
    b = pr["build"]
    out.append(C.record("D-XSFUT-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "weeks": b["weeks"],
                         "counts": {c: {k: b["counts"][c][k] for k in ("live_market_weeks", "used_market_weeks", "median_used")} for c in b["counts"]},
                         "class_sizes": b["class_sizes"], "rank_ties": b["rank_ties"], "xsn_vs_rebuilt": b["xsn_vs_rebuilt"],
                         "grep_2005_xs": b["grep_2005_xs"], "calib": pr["calib"], "sleeve_calib": pr["sleeve"]["calib_variants"],
                         "tilt_calib": pr["tilt"]["calib"], "tier3a": False},
                        "XSFUT premise descriptive (placeholder verdict); RB-1 exact; two premise fixes disclosed (sleeve centred families; "
                        "turnover-matched tilt family)", data="data/research/xsfut/premise.json"))
    C.log("[record]", [(r["id"], r["segment"], r["verdict"]) for r in out])
    return out


def diary() -> None:
    for e in json.loads(DIARY_PATH.read_text(encoding="utf-8")):
        C.diary(e["kind"], e["title"], e["body"], hyps=tuple(e.get("hyps", ("MEC-FUT-XS121-CLS", "DIR-FUT-XSSLV", "OVL-V11-XSTILT"))))
    C.log("[diary] done")


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
