"""TRENDHS verdicts, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendhs.record verdicts|record <registration commit> <premise commit>

TRT-V11-MKT writes two rows: llm_in_sample (the IS rule's segment verdict) and clean_holdout (the HO rank test's segment
verdict); the overall verdict (supports iff both pass; contradicts iff either contra holds) is in both rows' metrics.
Sidak at ledger n_trials (TREND, PROGRAM; origin's ledger files) is reported on the decisive and analytic p (harsh reading,
not the verdict). D-TRENDHS-0 writes one pooled descriptive row. TRT-V11-MKT-L is recorded by later.record at its read.
"""

from __future__ import annotations

import sys

from . import common as C


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    r = C.load("res_mkt.json")
    root = C.origin_ledger_root()
    fam = family_of(C.FAMILY[C.PRIMARY], root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    sid = {}
    for seg, p, pa in (("IS", r["is_rule"].get("decisive_p"), r["is_rule"].get("decisive_p_analytic")), ("HO", r["ho"].get("decisive_p"), r["ho"].get("decisive_p_analytic"))):
        sid[seg] = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"]), "family_analytic": C.sidak(pa, nt[fam]),
                    "program_analytic": C.sidak(pa, nt["PROGRAM"])}
    return {"ledger_family": fam, "n_trials": nt, "sidak": sid, "verdict": r["verdict"], "verdict_IS": r["verdict_IS"], "verdict_HO": r["verdict_HO"]}


def _slim(t: dict) -> dict:
    keep = ("n", "k", "groups", "rho", "partial", "p_perm_rho", "p_perm_partial", "boot_market_rho", "boot_class_rho", "boot_market_partial",
            "boot_class_partial", "fisher_rho", "fisher_partial", "p_perm", "boot", "fisher", "decisive_p", "decisive_p_analytic", "pass", "contra", "verdict")
    return {k: t[k] for k in keep if k in t}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    r = C.load("res_mkt.json")
    pr = C.load("premise.json")
    reg = C.origin_registry()
    a = r["arms"]
    arms = {"partial_dummies_only": a["partial_dummies_only"], "partial_vov_fc_only": a["partial_vov_fc_only"], "per_group": a["per_group"],
            "group_means_spearman": a["group_means_spearman"], "weekly": {"test": _slim(a["weekly"]["test"]), "rule": a["weekly"]["rule"]},
            "V0": {"units": a["V0"]["units"], "test": _slim(a["V0"]["test"]), "rule": a["V0"]["rule"]}, "V0_HO": _slim(a["V0_HO"]),
            "roll_exclude": {"excluded": a["roll_exclude"]["excluded"], "test": _slim(a["roll_exclude"]["test"]), "rule": a["roll_exclude"]["rule"]},
            "HO_vs_H2_ranks": _slim(a["HO_vs_H2_ranks"]), "HO_wide_units": {"n": len(a["HO_wide_units"]["units"]), "test": _slim(a["HO_wide_units"]["test"])}}
    common = {"registered": reg_commit, "premise_commit": premise_commit, "family": C.FAMILY[C.PRIMARY], "ledger_family": V["ledger_family"], "n_trials": V["n_trials"],
              "overall_verdict": r["verdict"], "verdict_IS": r["verdict_IS"], "verdict_HO": r["verdict_HO"], "units": r["units"], "n_units": len(r["units"])}
    p, ru = r["primary"], r["is_rule"]
    C.record(C.PRIMARY, "llm_in_sample", r["verdict_IS"],
             common | {"segment_def": f"halves {C.H1[0]} .. {C.H1[1]} / {C.H2[0]} .. {C.H2[1]} (in-sample history)", "primary": _slim(p), "rule": ru,
                       "decisive_p": ru.get("decisive_p"), "decisive_p_analytic": ru.get("decisive_p_analytic"), "sidak": V["sidak"]["IS"], "arms": arms},
             note=(f"TRENDHS TRT-V11-MKT IS: {r['verdict_IS']}; Spearman of per-market V11 Sharpe 2005-15 vs 2016-26H1 {p['rho']:.3f} "
                   f"(lb90 {ru['lb90_rho']:.3f}), partial {p['partial']:.3f} (lb90 {ru['lb90_partial']:.3f}), n {p['n']}; overall {r['verdict']}"),
             data="data/research/trendhs/res_mkt.json", registry=reg)
    h = r["ho"]
    C.record(C.PRIMARY, "clean_holdout", r["verdict_HO"],
             common | {"segment_def": f"{C.HO[0]} .. frozen cache end (2026-12-22); IS full-period ranks", "ho": _slim(h), "ho_units": r["ho_units"],
                       "decisive_p": h.get("decisive_p"), "decisive_p_analytic": h.get("decisive_p_analytic"), "sidak": V["sidak"]["HO"]},
             note=(f"TRENDHS TRT-V11-MKT HO: {r['verdict_HO']}; Spearman of IS full-period vs 2026-07 .. 12-22 per-market V11 Sharpe {h['rho']:.3f}, "
                   f"decisive p {h['decisive_p']:.3g}, n {h['n']}; overall {r['verdict']}; later read TRT-V11-MKT-L on or after {C.LATER_READ}"),
             data="data/research/trendhs/res_mkt.json", registry=reg)
    C.record("D-TRENDHS-0", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
              "rb1": {k: pr["a"][k] for k in ("recon", "published", "mine", "inst_sum_minus_net_max", "ideation13_npz_max_abs_diff")}, "v0": pr["b"],
              "counts": {k: pr["c"][k] for k in ("n_markets", "n_units", "n_ho_units", "n_ho_sessions", "units_by_group", "k_controls")},
              "forward": {k: pr["e"][k] for k in ("marks_firstseen_rows", "forward_last_bar", "book_vs_marks_latest_max_abs_diff", "book_vs_marks_firstseen_max_abs_diff",
                                                  "IS_inst_forward_vs_frozen_max_abs_diff")},
              "power": pr["g"]["grid"], "runtime": pr["h"]},
             note="TRENDHS premise outputs: RB-1 reproductions (V11_trendonly, published perf, per-market sums, V0), counts, roll caveat, forward feed, power (descriptive placeholder verdict)",
             data="data/research/trendhs/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
