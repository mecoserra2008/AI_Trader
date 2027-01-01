"""HOLOPT result rows (block rules as registered, d86ae35).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holopt.record <registration commit> <premise commit>

D-HOLOPT-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-IEV-USHOL and
MEC-HOLVRP-BTC: llm_in_sample and clean_holdout with Holm within HOLOPT and Sidak at ledger n_trials(OPTIONS) and PROGRAM as
harsh readings. The later reads write nothing today (holopt.later.read after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C

SEGN = {"MEC-IEV-USHOL": "2020 / 2021-22 / 2023-24H1 / 2024H2-26H1", "MEC-HOLVRP-BTC": "2021-22 / 2023-24H1 / 2024H2-26H1"}
WHAT = {"MEC-IEV-USHOL": "lev = ln w1(H) - mean ln w1(matched) (BTC D+1 ATM total implied variance at 08:00 UTC, OPTREL's rows)",
        "MEC-HOLVRP-BTC": "g = ln(RV_08 / w1)(H) - mean ln(RV_08 / w1)(matched) (bn1h realised over 08:00 -> 08:00 against w1)"}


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
    C.record("D-HOLOPT-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "coverage": a["coverage"], "gap_vs_hand": a["gap_vs_hand_2020_2026"],
              "rb1": {k: v for k, v in b.items() if k != "checks"},
              "ps1d": {h: {p: {k: v for k, v in c[h][p].items() if k not in ("placebo_meta",)} for p in ("IS", "HO")} for h in ("MEC-IEV-USHOL", "MEC-HOLVRP-BTC")},
              "pins": P["e"]["pins"]},
             note=("HOLOPT premise outputs: 67 NYSE holidays 2020-26 (QQQ gap list = rule-based list; 12-22 artefact excluded); usable w1 "
                   "7 / 18 / 15 / 21 IS, 3 HO; RB-1 OPTREL's five BTC days and 31 w1 equal (0.0), USHOL's era lr equal (1e-12); the spec's "
                   "weekday x month design null was liberal on cluster-shift placebo worlds (lev contradiction 0.133, g pass 0.133) and the "
                   "registered lines are the more conservative of the two (sizes <= 0.05); power lev 0.38 at -0.10, g 0.93 at -0.30; HO "
                   "powers < 0.5 -> two later reads (descriptive placeholder verdict)"),
             data="data/research/holopt/premise.json", registry=registry)
    for hid in ("MEC-IEV-USHOL", "MEC-HOLVRP-BTC"):
        r = R[hid]
        V, I, H = r["verdict"], r["IS"], r["HO"]
        p = r["decisive_p_IS"]
        sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
        common = {"registered": reg, "premise_commit": prem, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY,
                  "prior": C.PRIOR[hid], "thr_equals_premise": r["thr_equals_premise"]}
        arms = R["arms"] if hid == "MEC-IEV-USHOL" else {k: R["arms"][k] for k in ("o6f_rv1_over_w1_with_2020", "realised_rv08_lr")}
        slim_arms = {k: {p2: {kk: vv for kk, vv in v[p2].items() if kk != "per_day"} for p2 in ("IS", "HO") if p2 in v} for k, v in arms.items()}
        seen = " SEEN: half of g (USHOL's realised side) was printed before registration." if hid == "MEC-HOLVRP-BTC" else ""
        C.record(hid, "llm_in_sample", V["llm_in_sample"],
                 common | {"segment": {k: v for k, v in I.items() if k != "per_day"}, "per_day": I["per_day"], "decisive_p": p,
                           "holm_programme": R["holm_IS"][hid], "sidak": sid, "arms": slim_arms,
                           "power_premise": c[hid]["IS"]["power"]},
                 note=(f"HOLOPT {hid} llm_in_sample: {V['llm_in_sample']}; {WHAT[hid]} on {I['n']} NYSE holidays ({SEGN[hid]}): pooled "
                       f"{I['mean']:.3f} (pass line {I['thr']['pass_q05']:.4f}, contradiction {I['thr']['contra_q95']:.4f}); eras "
                       f"{', '.join(f'{k} {v:.3f}' for k, v in I['cell_means'].items())}; p (max of design null / placebo) {p:.4g}; "
                       f"Holm {R['holm_IS'][hid]:.4g}; Sidak OPTIONS {sid['family']:.3g} / PROGRAM {sid['program']:.3g}.{seen}"),
                 data="data/research/holopt/res.json", registry=registry)
        C.record(hid, "clean_holdout", V["clean_holdout"],
                 common | {"segment": {k: v for k, v in H.items() if k != "per_day"}, "per_day": H["per_day"],
                           "power_premise": c[hid]["HO"]["power"], "later_read": f"{hid}-L"},
                 note=(f"HOLOPT {hid} clean_holdout: {V['clean_holdout']}; 3 holidays 2026-07-03 / 09-07 / 11-26: mean {H['mean']:.3f} "
                       f"(pass line {H['thr']['q05']:.4f}, contradiction {H['thr']['q95']:.4f}); per day "
                       f"{', '.join(f'{d} {x:.3f}' for d, _, x, _ in H['per_day'])}; leave-one-out {H['loo_range'][0]:.3f} .. "
                       f"{H['loo_range'][1]:.3f}; premise HO power < 0.5 (IP-1: {hid}-L reads 2027).{seen}"),
                 data="data/research/holopt/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
