"""WKIEV result rows (block rules as registered, 8a5b660).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkiev.record <registration commit> <premise commit>

D-WKIEV-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-IEV-WKTREND,
MEC-IEV-WKND and MEC-IEV-HOLWK: llm_in_sample and clean_holdout, Holm within WKIEV and Sidak at ledger n_trials(OPTIONS) and
PROGRAM as harsh readings (the decisive p of all three sits at or near the 1 / 4,001 Monte Carlo floor: Sidak is bounded by
resolution). The later reads write nothing today (wkiev.later.read after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C


def _slim(d: dict, drop=("per_day", "per_holiday")) -> dict:
    return {k: v for k, v in d.items() if k not in drop}


def main(reg: str, prem: str) -> None:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abce"}
    R = C.load("res.json")
    a, b, c = P["a"], P["b"], P["c"]
    C.record("D-WKIEV-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "coverage": a["coverage"], "saturday_rows": a["saturday_rows"],
              "holidays_usable": a["holidays_usable"], "rb1": {k: v for k, v in b.items() if k != "checks"},
              "ps1d": {"level": {k: v for k, v in c["level"].items() if k != "lines"}, "trend": c["trend"], "holwk": c["holwk"]},
              "pins": P["e"]["pins"]},
             note=("WKIEV premise outputs: usable Saturdays 41 / 95 / 75 / 93 IS, 21 HO; holidays 7 / 18 / 15 / 21, 3 HO; RB-1 HOLOPT pooled "
                   "lev -0.15966 and period means equal (1e-12), every OPTREL NFP / CPI lev equal (0.0); single null families liberal on "
                   "relabelled-Tuesday worlds (relabel null 7.6 % in 2023-24H1, 13-week worlds 16 % in HO), registered lines the most "
                   "conservative (sizes <= 0.057); power trend 0.85 at -0.03 / yr, level 0.27 at -0.10, Delta 0.46 at +0.10; HO powers "
                   "< 0.5 -> three later reads (descriptive placeholder verdict)"),
             data="data/research/wkiev/premise.json", registry=registry)
    common = {"registered": reg, "premise_commit": prem, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY}
    arms = {k: (_slim(v) if "level" not in v else {"level": _slim(v["level"]), "trend": v["trend"]}) for k, v in R["arms"].items()}
    holm = R["holm_IS"]
    # ---------------------------------------------------------------- MEC-IEV-WKND
    h = "MEC-IEV-WKND"
    r = R[h]
    L = r["level"]
    p = r["decisive_p_IS"]
    sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
    cells = ", ".join(f"{s} {L['means'][s]:.3f} (line {L['lines'][s]['lo']:.3f})" for s in ("P2020", "E1", "E2", "E3"))
    C.record(h, "llm_in_sample", r["verdict"]["llm_in_sample"],
             common | {"prior": C.PRIOR[h], "rule": r["rule"], "means": L["means"], "n": L["n"], "lines": L["lines"], "pooled_mean": L["pooled_mean"],
                       "pooled_lines": L["pooled"], "p_low": L["p_low"], "loo": L["loo"], "per_day": {s: L["per_day"][s] for s in ("P2020", "E1", "E2", "E3")},
                       "decisive_p": p, "holm_programme": holm[h], "sidak": sid, "arms": arms, "power_premise": c["level"]["power_joint"]},
             note=(f"WKIEV {h} llm_in_sample: {r['verdict']['llm_in_sample']}; lev_sat = ln w1(Sat) - mean ln w1(Tue-Thu of the same and adjacent "
                   f"weeks) on 304 IS Saturdays: {cells}; every period below its most conservative line; pooled {L['pooled_mean']:.3f}; p (max over "
                   f"periods and families) {p:.4g} (Monte Carlo floor 1 / 4,001 in three periods); Holm {holm[h]:.4g}; Sidak OPTIONS "
                   f"{sid['family']:.3g} / PROGRAM {sid['program']:.3g}."),
             data="data/research/wkiev/res.json", registry=registry)
    C.record(h, "clean_holdout", r["verdict"]["clean_holdout"],
             common | {"prior": C.PRIOR[h], "ho_rule": r["ho_rule"], "mean": L["means"]["HO"], "n": L["n"]["HO"], "lines": L["lines"]["HO"],
                       "loo": L["loo"]["HO"], "per_day": L["per_day"]["HO"], "power_premise": c["level"]["power_ho"], "later_read": f"{h}-L"},
             note=(f"WKIEV {h} clean_holdout: {r['verdict']['clean_holdout']}; 21 HO Saturdays 2026-07-04 .. 12-12: mean {L['means']['HO']:.3f} "
                   f"(lower line {L['lines']['HO']['lo']:.3f}, upper {L['lines']['HO']['hi']:.3f}); leave-one-out {L['loo']['HO'][0]:.3f} .. "
                   f"{L['loo']['HO'][1]:.3f}; premise HO power 0.28 at -0.10 (IP-1: {h}-L reads 2027)."),
             data="data/research/wkiev/res.json", registry=registry)
    # ---------------------------------------------------------------- MEC-IEV-WKTREND
    h = "MEC-IEV-WKTREND"
    r = R[h]
    T, HD = r["trend"], r["ho_diff"]
    p = r["decisive_p_IS"]
    sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
    C.record(h, "llm_in_sample", r["verdict"]["llm_in_sample"],
             common | {"prior": C.PRIOR[h], "trend": T, "decisive_p": p, "holm_programme": holm[h], "sidak": sid,
                       "arms": {k: arms[k] for k in ("sun", "fri", "rmse_filtered", "trend_without_2020", "gap_rv08_over_w1", "realised_rv08_lr", "ETH_sat")},
                       "power_premise": c["trend"]["power"]},
             note=(f"WKIEV {h} llm_in_sample: {r['verdict']['llm_in_sample']}; OLS slope of lev_sat on years since 2020 {T['slope_per_year']:.4f} per "
                   f"year (line {T['lines']['slope_lo']:.4f}), Newey-West t {T['hac_t']:.2f} (line {T['lines']['t_lo']:.2f}), 2024H2-26H1 minus "
                   f"2021-22 {T['era_diff_E3_minus_E1']:.3f}; period means {', '.join(f'{k} {v:.3f}' for k, v in T['cell_means'].items())} (a shift "
                   f"through 2022H2-2024H1, flat since: post hoc, report); p {p:.4g} (Monte Carlo floor); Holm {holm[h]:.4g}; Sidak OPTIONS "
                   f"{sid['family']:.3g} / PROGRAM {sid['program']:.3g}."),
             data="data/research/wkiev/res.json", registry=registry)
    C.record(h, "clean_holdout", r["verdict"]["clean_holdout"],
             common | {"prior": C.PRIOR[h], "ho_diff": HD, "power_premise": c["trend"]["ho_diff"]["power"], "later_read": f"{h}-L"},
             note=(f"WKIEV {h} clean_holdout: {r['verdict']['clean_holdout']}; HO mean - 2021-22 mean {HD['diff']:.3f} (lower line {HD['lo']:.3f}, "
                   f"upper {HD['hi']:.3f}); the HO Saturdays keep the 2023-26 depth (HO {R['MEC-IEV-WKND']['level']['means']['HO']:.3f}); premise HO "
                   f"power 0.19 at -0.10 (IP-1: {h}-L reads 2027)."),
             data="data/research/wkiev/res.json", registry=registry)
    # ---------------------------------------------------------------- MEC-IEV-HOLWK
    h = "MEC-IEV-HOLWK"
    r = R[h]
    I, H = r["IS"], r["HO"]
    p = r["decisive_p_IS"]
    sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
    C.record(h, "llm_in_sample", r["verdict"]["llm_in_sample"],
             common | {"prior": C.PRIOR[h], "segment": _slim(I), "per_holiday": I["per_holiday"], "decisive_p": p, "holm_programme": holm[h],
                       "sidak": sid, "power_premise": c["holwk"]["power"],
                       "seen": "the holiday side (HOLOPT lev -0.160 pooled) was printed before registration"},
             note=(f"WKIEV {h} llm_in_sample: {r['verdict']['llm_in_sample']}; Delta = lev_hol - lev_sat weighted by holiday count "
                   f"{I['delta']:.3f} (upper line {I['lines']['hi']:.3f}); per period {', '.join(f'{k} {v:+.3f}' for k, v in I['delta_cells'].items())} "
                   f"(holidays {', '.join(f'{v:.3f}' for v in I['hol_means'].values())} vs Saturdays {', '.join(f'{v:.3f}' for v in I['sat_means'].values())}); "
                   f"p {p:.4g} (Monte Carlo floor); Holm {holm[h]:.4g}; Sidak OPTIONS {sid['family']:.3g} / PROGRAM {sid['program']:.3g}. SEEN: the "
                   f"holiday side (HOLOPT)."),
             data="data/research/wkiev/res.json", registry=registry)
    C.record(h, "clean_holdout", r["verdict"]["clean_holdout"],
             common | {"prior": C.PRIOR[h], "segment": _slim(H), "per_holiday": H["per_holiday"], "power_premise": c["holwk"]["ho"]["power"],
                       "later_read": f"{h}-L"},
             note=(f"WKIEV {h} clean_holdout: {r['verdict']['clean_holdout']}; 3 HO holidays (mean {H['hol_means']['HO']:.3f}) vs 21 HO Saturdays "
                   f"({H['sat_means']['HO']:.3f}): Delta {H['delta']:.3f} inside the lines {H['lines']['lo']:.3f} .. {H['lines']['hi']:.3f}; premise "
                   f"HO power 0.10 at +0.10 (IP-1: {h}-L reads 2027)."),
             data="data/research/wkiev/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
