"""FUTHZ bookkeeping (added after the run; not frozen): the result rows via hypotheses.record (captured appends), and the
programme's diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futhz.record [rows|diary]
"""

from __future__ import annotations

import sys

from . import common as C

DATA = "data/research/futhz/res_tsm.json, res_tilt.json, res_wkrev.json, res_multi.json"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    t, tl, w, mu, pr = (C.load(n) for n in ("res_tsm.json", "res_tilt.json", "res_wkrev.json", "res_multi.json", "premise.json"))
    nT, nP = mu["n_trials"]["TREND"], mu["n_trials"]["PROGRAM"]
    base = {"ledger_family": "TREND", "registry_family": C.FAM, "n_family": nT, "n_program": nP, "post_hoc": False, "tier3a": False}
    out = []
    # MEC-FUT-TSMTERM
    h = "MEC-FUT-TSMTERM"
    dp = mu["decisive_p"][h]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        cells = ("IS", "P1", "P2", "P3", "PRE") if ck == "IS" else ("HO",)
        m = dict(base, prior=C.PRIOR[h], decisive_p=dp, holm_block=mu["holm"][h], sidak_family=sidak(dp, nT), sidak_program=sidak(dp, nP),
                 b={L: {c: t["b"][L][c] for c in cells} for L in t["b"]}, lines={L: {c: t["lines"][L][c] for c in cells} for L in t["lines"]},
                 p={L: {c: t["p"][L][c] for c in cells} for L in t["p"]},
                 diag_t_dk={L: {c: t["diag"][L][c]["t_dk"] for c in cells} for L in t["diag"]},
                 aggregates={k: {c: v[c] for c in cells} for k, v in t["aggregates"].items()})
        if ck == "IS":
            m.update({"rule": t["rule"], "arms": t["arms"]})
        else:
            m["ho_conditions"] = t["ho"]["conditions"]
        b = t["b"]
        note = (f"FUTHZ {h} {seg}: pooled FE sign-regressor slopes b1 / b4 / b26 / b52 "
                + (f"P1 {b['1']['P1']:+.4f} / {b['4']['P1']:+.4f} / {b['26']['P1']:+.4f} / {b['52']['P1']:+.4f}, "
                   f"P2 {b['1']['P2']:+.4f} / {b['4']['P2']:+.4f} / {b['26']['P2']:+.4f} / {b['52']['P2']:+.4f}, "
                   f"P3 {b['1']['P3']:+.4f} / {b['4']['P3']:+.4f} / {b['26']['P3']:+.4f} / {b['52']['P3']:+.4f} (IS {b['52']['IS']:+.4f} at 52); "
                   "no condition of the claim holds in any period; P3 slow coefficients below their lower lines (b26 -0.072 vs -0.037, p 0.002; "
                   "b52 -0.049, p 0.027); fast-up contradiction in 0 periods"
                   if ck == "IS" else
                   f"HO {b['1']['HO']:+.4f} / {b['4']['HO']:+.4f} / {b['26']['HO']:+.4f} / {b['52']['HO']:+.4f} (26 weeks; lines about +-0.1-0.2)"))
        out.append(C.record(h, seg, t["verdicts"][seg], m, note, data=DATA))
    # OVL-V11-SPEEDTILT
    h = "OVL-V11-SPEEDTILT"
    dp = mu["decisive_p"][h]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = dict(base, prior=C.PRIOR[h], decisive_p=tl["p"][ck]["pos"], p_lo=tl["p"][ck]["neg"], holm_block=mu["holm"][h],
                 sidak_family=sidak(dp, nT), sidak_program=sidak(dp, nP), D=tl["D"][ck], lo=tl["lines"][ck]["lo"], hi=tl["lines"][ck]["hi"],
                 per_family=tl["lines"][ck]["per_family"], perf=tl["perf"][ck])
        if ck == "IS":
            m.update({"periods": {q: {"D": tl["D"][q], "lo": tl["lines"][q]["lo"], "hi": tl["lines"][q]["hi"]} for q in C.PER},
                      "weights": tl["weights"], "D_cost2x_IS": tl["D_cost2x_IS"]})
        note = (f"FUTHZ {h} {seg}: net Sharpe tilt {tl['perf'][ck]['tilt']:.3f} vs V11 {tl['perf'][ck]['v11']:.3f}, D {tl['D'][ck]:+.4f} vs lines "
                f"{tl['lines'][ck]['lo']:+.3f} / {tl['lines'][ck]['hi']:+.3f}; corr {tl['perf'][ck]['corr']:.4f}"
                + ("; weights lean to EWMAC 16/64 (0.42-0.74) because lags 1, 4 and 13 all map there and 2000-09 dominates the expanding fits"
                   if ck == "IS" else ""))
        out.append(C.record(h, seg, tl["verdicts"][seg], m, note, data=DATA))
    # DIR-FUT-WKREV
    h = "DIR-FUT-WKREV"
    dp = mu["decisive_p"][h]
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = dict(base, prior=C.PRIOR[h], decisive_p=w["p"][ck]["pos"], p_lo=w["p"][ck]["neg"], holm_block=mu["holm"][h],
                 sidak_family=sidak(dp, nT), sidak_program=sidak(dp, nP), sharpe=w["sharpe"][ck], sharpe_gross=w["sharpe_gross"][ck],
                 sharpe_cost2x=w["sharpe_cost2x"][ck], lo=w["lines"][ck]["lo"], hi=w["lines"][ck]["hi"], per_family=w["lines"][ck]["per_family"])
        if ck == "IS":
            m.update({"periods": {q: {"sharpe": w["sharpe"][q], "lo": w["lines"][q]["lo"]} for q in C.PER},
                      "corr_v11_weekly_IS": w["corr_v11_weekly_IS"], "ann_vol_IS": w["ann_vol_IS"], "cost_per_year_IS": w["cost_per_year_IS"]})
        note = (f"FUTHZ {h} {seg}: reversal sleeve net Sharpe {w['sharpe'][ck]:+.3f} (gross {w['sharpe_gross'][ck]:+.3f}, 2x costs "
                f"{w['sharpe_cost2x'][ck]:+.3f}) vs lines {w['lines'][ck]['lo']:+.3f} / {w['lines'][ck]['hi']:+.3f}"
                + (f"; P1 {w['sharpe']['P1']:+.3f}, P2 {w['sharpe']['P2']:+.3f}, P3 {w['sharpe']['P3']:+.3f}; weekly corr with V11 "
                   f"{w['corr_v11_weekly_IS']:+.2f}" if ck == "IS" else ""))
        out.append(C.record(h, seg, w["verdicts"][seg], m, note, data=DATA))
    b = pr["build"]
    out.append(C.record("D-FUTHZ-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"], "rb1": b["rb1"], "panel": b["panel"],
                         "families": b["families"], "calib": {k: {kk: pr["calib"][k][kk] for kk in ("false_support", "false_contradict",
                                                                                                   "false_reversal_all_periods")}
                                                              for k in ("shift_worlds", "flip_worlds", "planted_worlds")},
                         "power": {k: v["power_rule"] for k, v in pr["power"].items() if isinstance(v, dict)},
                         "wkrev_costs": pr["wkrev"]["costs"], "wkrev_power": pr["wkrev"]["power"], "xcal": pr["xcal"], "tier3a": False},
                        "FUTHZ premise descriptive (placeholder verdict)", data="data/research/futhz/premise.json"))
    sp = pr["speeds"]
    out.append(C.record("D-V11-SPEEDS", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "shares": sp["share_of_pre_cap_forecast_variance_IS"], "turnover": sp["turnover_per_year_median"],
                         "speed_map": b["speed_map"], "placebo": sp["placebo"]["summary"], "tier3a": False},
                        "FUTHZ speed map descriptive (placeholder verdict)", data="data/research/futhz/premise_speeds.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


HYPS = ("MEC-FUT-TSMTERM", "OVL-V11-SPEEDTILT", "DIR-FUT-WKREV")
DIARY = (
    ("result", "FUTHZ results: no horizon structure in V11's futures after 2010; trend reversed at 13-52 weeks in 2023-26",
     "MEC-FUT-TSMTERM, OVL-V11-SPEEDTILT and DIR-FUT-WKREV all inconclusive / inconclusive (premise af595ac, registered 6d205cf, ledger "
     "dbdb017 before the run; run frozen at the premise commit). Pooled market-FE slopes of next week's vol-standardised return on the sign "
     "of the past L-week return, 46 markets: IS 2010-26H1 b1 -0.009, b4 -0.003, b13 -0.003, b26 -0.009, b52 +0.004 (lines about +-0.02); "
     "P1 all within +-0.01; P2 slow +0.011 / +0.023 (inside lines); P3 2023-26H1 b13 -0.046, b26 -0.072, b52 -0.049, all below their lower "
     "lines (p 0.007 / 0.002 / 0.027): time-series trend reversed at 3-12 months. The cross-sectional 52-week term is positive (IS +0.018, "
     "12-1 +0.017 vs shift line +0.020; P3 +0.019): V11's XS half, not its TS half, carried the ranking. 2005-09 b4 +0.040 at its line. "
     "Pooled OLS / market-clustered t reached -4 to -6 in P3 where Driscoll-Kraay gave -2.7 to -4.0. The walk-forward speed tilt changed "
     "nothing (D +0.001, lines -0.031 / +0.045; corr 0.997). The reversal sleeve lost net (IS -0.21, gross -0.04; P3 +0.05, HO +0.14; weekly "
     "corr with V11 -0.37). Report research/reports/futhz_2027-01-02.md."),
    ("decision", "FUTHZ bearing (proposed; user decision): keep V11's lookbacks and speed blend",
     "Nothing is applied. Proposed: keep V11's three EWMAC speeds and equal blend; after 2010 no horizon carries a measurable time-series "
     "edge on the 46 futures at weekly resolution, so a speed tilt has nothing to tilt toward (and the walk-forward tilt matched V11 to 0.001 "
     "Sharpe). The 2023-26 reversal at 13-52 weeks is one regime and the joint claim had no power; it is a watch item for V11's drawdown "
     "budget, not a reason to shorten or lengthen lookbacks. A reversal sleeve is not worth money net of costs. The cross-sectional half of "
     "V11's forecast is where the positive 52-week ranking sits; any V11 change should start there (V11SIG / FUTPC). Later reads "
     "MEC-FUT-TSMTERM-L, OVL-V11-SPEEDTILT-L and DIR-FUT-WKREV-L read calendar 2027 on or after 2028-01-15."),
    ("mistake", "FUTHZ mistakes: an ungoverned interpreter call, a CR-stripping registry candidate, a Holm test, a lag-to-speed map",
     "(1) Early on I tried to read a results line with a bare python; it was refused (ungoverned) and I used grep instead. (2) The first "
     "registration candidate stripped CR bytes from the whole registry (older blocks are CRLF), so gitguard flagged an append-only violation "
     "(23,189 lines rewritten); it was never pushed; rebuilt with origin's bytes raw and only my LF block appended. (3) My offline Holm test "
     "expected the wrong adjusted p; fixed in the test before the premise commit. (4) Post hoc: the speed map sends lags 1, 4 and 13 all to "
     "EWMAC 16/64, so the tilt leaned 0.42-0.74 on the fastest speed from summed coefficients; fixed before any outcome and disclosed, but a "
     "one-lag-per-speed map would have been cleaner. (5) The cotx long arm had a median of 2 live tickers in 1988-2009 (yfinance =F history "
     "is short): uninformative, reported as such. (6) The ideation's RB-1 label (0.47 'static') and its 0.35 power were both wrong; disclosed "
     "in the premise."),
)


def diary() -> None:
    for kind, title, body in DIARY:
        C.diary(kind, title, body, hyps=HYPS)
    C.log("[diary]", len(DIARY))


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
