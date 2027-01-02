"""WKDGAP result rows (block rules as registered, a33f5c3).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkdgap.record <registration commit> <premise commit>

D-WKDGAP-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-IEV-SUNGAP,
MEC-IEV-FRIGAP and MEC-IEV-WKLEARN: llm_in_sample and clean_holdout, Holm within WKDGAP on the registered decisive p and
Sidak at ledger n_trials(OPTIONS) and PROGRAM as harsh readings. The later reads write nothing today (after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C


def _slim(d: dict, drop=("per_day",)) -> dict:
    return {k: v for k, v in d.items() if k not in drop}


def main(reg: str, prem: str) -> None:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    R = C.load("res.json")
    ph = C.load("posthoc_overlap.json") if (C.OUT / "posthoc_overlap.json").exists() else None
    a, b, c, d = P["a"], P["b"], P["c"], P["d"]
    C.record("D-WKDGAP-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "coverage": a["coverage"], "release_fridays_excluded": a["release_fridays_excluded"],
              "eth": a["eth"], "learn_grid": a["learn"], "rb1": {k: v for k, v in b.items() if k not in ("checks", "wkiev_part_b")},
              "ps1d_gap": {k: v for k, v in c.items() if k != "checks"}, "ps1d_learn": {k: v for k, v in d.items() if k != "checks"},
              "pins": P["e"]["pins"]},
             note=("WKDGAP premise outputs: usable Sundays 87 / 74 / 93, HO 21; Fridays 75 / 58 / 73, HO 18 (release Fridays dropped); "
                   "WKLEARN 245 IS / 13 HO weeks; RB-1 WKIEV Sunday / Friday levs and Saturday gap -0.628 / -0.516 / -0.067 (HO -0.155) and "
                   "HOLOPT pooled -0.15966 equal (1e-12); HO gap rule at 0.05 lines size 0.061 -> HO lines 0.025 / 0.975 (<= 0.029); "
                   "relabel family alone 7.1 % under dispersion mismatch; WKLEARN F2 alone 8-10 %, rule 0.00-0.04 / contradiction 0.06; "
                   "power gaps 0.40 / 0.92 at -0.10 / -0.20, WKLEARN 0.28 / 0.72 at beta 0.5 / 1.0; HO powers < 0.5 -> three later "
                   "reads (descriptive placeholder verdict)"),
             data="data/research/wkdgap/premise.json", registry=registry)
    common = {"registered": reg, "premise_commit": prem, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY}
    holm = R["holm_IS"]
    A = R["arms"]
    # ---------------------------------------------------------------- gaps
    arms_of = {"MEC-IEV-SUNGAP": {k: A[k] for k in ("monday_gap", "monday_decomposition", "ETH_sun_gap", "sunday_cme_split_realised_lr",
                                                    "sunday_gap_by_half_year")},
               "MEC-IEV-FRIGAP": {k: A[k] for k in ("friday_gap_no_holiday_fridays", "ETH_fri_gap", "friday_gap_by_half_year")}}
    for h, day in (("MEC-IEV-SUNGAP", "Sundays"), ("MEC-IEV-FRIGAP", "Fridays")):
        r = R[h]
        g = r["gap"]
        p = r["decisive_p_IS"]
        pc = g["pooled_p_high"]
        sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"]),
               "contra_family": C.sidak(pc, nt[fam]), "contra_program": C.sidak(pc, nt["PROGRAM"])}
        cells = ", ".join(f"{s} {g['means'][s]:+.3f} (lines {g['lines'][s]['lo']:+.3f} / {g['lines'][s]['hi']:+.3f})" for s in C.GAP_SEGS)
        dec = r["decomposition"]
        C.record(h, "llm_in_sample", r["verdict"]["llm_in_sample"],
                 common | {"prior": C.PRIOR[h], "rule": g["rule"], "means": g["means"], "n": g["n"], "lines": g["lines"], "pooled_mean": g["pooled_mean"],
                           "pooled_lines": g["pooled"], "p_low_pooled": p, "p_high_pooled": pc, "p_high_cells": g["p_high"],
                           "per_day": {s: g["per_day"][s] for s in C.GAP_SEGS}, "decisive_p": p, "holm_programme": holm[h], "sidak": sid,
                           "decomposition": dec, "arms": arms_of[h], "power_premise": c["min_power"]},
                 note=(f"WKDGAP {h} llm_in_sample: {r['verdict']['llm_in_sample']}; g = ln(RV_08 / w1) - mean over WKIEV's matched Tue-Thu days on "
                       f"{sum(g['n'][s] for s in C.GAP_SEGS)} IS {day}: {cells}; pooled {g['pooled_mean']:+.3f} (lines {g['pooled']['lo']:+.3f} / "
                       f"{g['pooled']['hi']:+.3f}); p_low {p:.4g}, p_high {pc:.4g}; implied lev {', '.join(f'{v:+.2f}' for v in list(dec['implied_lev'].values())[:3])}, "
                       f"realised lr {', '.join(f'{v:+.2f}' for v in list(dec['realised_lr'].values())[:3])}; Holm {holm[h]:.4g}; Sidak OPTIONS "
                       f"{sid['family']:.3g} / PROGRAM {sid['program']:.3g} (contradiction side {sid['contra_family']:.3g} / {sid['contra_program']:.3g})."),
                 data="data/research/wkdgap/res.json", registry=registry)
        C.record(h, "clean_holdout", r["verdict"]["clean_holdout"],
                 common | {"prior": C.PRIOR[h], "ho_rule": g["ho_rule"], "mean": g["means"]["HO"], "n": g["n"]["HO"], "lines": g["lines"]["HO"],
                           "per_day": g["per_day"]["HO"], "power_premise": c["min_ho_power"], "later_read": f"{h}-L"},
                 note=(f"WKDGAP {h} clean_holdout: {r['verdict']['clean_holdout']}; {g['n']['HO']} HO {day} 2026-07 .. 12-17: mean "
                       f"{g['means']['HO']:+.3f} inside the 0.025 / 0.975 lines {g['lines']['HO']['lo']:+.3f} / {g['lines']['HO']['hi']:+.3f}; "
                       f"premise HO power < 0.5 (IP-1: {h}-L reads 2027)."),
                 data="data/research/wkdgap/res.json", registry=registry)
    # ---------------------------------------------------------------- WKLEARN
    h = "MEC-IEV-WKLEARN"
    r = R[h]
    st, ln = r["IS"]["stat"], r["IS"]["lines"]
    p = r["decisive_p_IS"]
    sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
    C.record(h, "llm_in_sample", r["verdict"]["llm_in_sample"],
             common | {"prior": C.PRIOR[h], "stat": st, "lines": ln, "rule": r["IS"]["rule"], "decisive_p": p, "holm_programme": holm[h],
                       "sidak": sid, "arms": r["arms"], "posthoc_no_overlap": ph, "power_premise": d["power_learning"],
                       "saturday_gap_by_half_year": A["saturday_gap_by_half_year"]},
             note=(f"WKDGAP {h} llm_in_sample: {r['verdict']['llm_in_sample']}; weekly lev_sat on the trailing / coming 13 weeks' realised "
                   f"Saturday log ratio, {int(st['n'])} IS weeks: b_back {st['b_back']:+.3f}, b_fwd {st['b_fwd']:+.3f}, D {st['D']:+.3f} (lines "
                   f"{ln['lo']:+.3f} / {ln['hi']:+.3f}, most conservative of AAFT / symmetric planted / AR(1) surrogates; corr(xb, xf) "
                   f"{st['corr_xb_xf']:.2f}); p {p:.4g}; Holm {holm[h]:.4g}; Sidak OPTIONS {sid['family']:.3g} / PROGRAM {sid['program']:.3g}. "
                   f"Arms: break dates realised {r['arms']['break_r']['date']}, implied {r['arms']['break_y']['date']}; post hoc no-overlap "
                   f"windows D {ph['no_overlap_gap2']['stat']['D']:+.3f} (line {ph['no_overlap_gap2']['hi']:+.3f})." if ph else ""),
             data="data/research/wkdgap/res.json", registry=registry)
    sh, lh = r["HO"]["stat"], r["HO"]["lines"]
    C.record(h, "clean_holdout", r["verdict"]["clean_holdout"],
             common | {"prior": C.PRIOR[h], "stat": sh, "lines": lh, "rule": r["HO"]["rule"], "power_premise": d["ho_power_beta1"], "later_read": f"{h}-L"},
             note=(f"WKDGAP {h} clean_holdout: {r['verdict']['clean_holdout']}; {int(sh['n'])} HO weeks: D {sh['D']:+.3f} inside the lines "
                   f"{lh['lo']:+.2f} / {lh['hi']:+.2f} (corr(xb, xf) {sh['corr_xb_xf']:.2f}); premise HO power 0.00 (IP-1: {h}-L reads 2027)."),
             data="data/research/wkdgap/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
