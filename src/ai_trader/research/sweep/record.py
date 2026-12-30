"""SWEEP verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sweep.record verdicts|record <registration commit> <premise commit>

TRT-SWEEP-SHARE is the primary (its own Holm over rho and the partial at level 0.10, no block adjustment). The secondaries
MEC-SWEEP-LIQ, MEC-AS1-CLUSTER, OSA-SWEEP-OWN, MEC-SWEEP-D3 and MON-SWEEP-TAKE: Holm over the decisive p of those that ran; a
secondary supports only if it passes its own rule and its Holm-adjusted p < 0.05; it contradicts if its own fail condition
holds. Holm over all ids that ran and Sidak at ledger n_trials (each id's ledger family and PROGRAM, from origin's ledger
files) are reported, on the bootstrap / permutation p and on the analytic companion. Every sample is after the knowledge
cutoff, so each id writes one clean_holdout row (Part A / B inside the metrics); D-SWEEP-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.sweep import common as C

FILES = {"TRT-SWEEP-SHARE": "res_trt.json", "MEC-SWEEP-LIQ": "res_liq.json", "MEC-AS1-CLUSTER": "res_cluster.json", "OSA-SWEEP-OWN": "res_osa.json",
         "MEC-SWEEP-D3": "res_d3.json", "MON-SWEEP-TAKE": "res_take.json"}


def _load_all() -> dict:
    return {h: C.load(f) for h, f in FILES.items()}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = _load_all()
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs = C.holm({h: R[h].get("decisive_p") for h in C.SECONDARIES})
    hsa = C.holm({h: R[h].get("decisive_p_analytic") for h in C.SECONDARIES})
    ha = C.holm({h: R[h].get("decisive_p") for h in R})
    haa = C.holm({h: R[h].get("decisive_p_analytic") for h in R})
    out = {}
    for h, r in R.items():
        if h == C.PRIMARY:
            v = r["verdict"]
        elif r.get("run") is False:
            v = "inconclusive"
        else:
            v = "supports" if (r["pass_"] and hs[h] is not None and hs[h] < 0.05) else "contradicts" if r["contra"] else "inconclusive"
        out[h] = {"verdict": v, "own_rule": r.get("verdict"), "pass": r.get("pass_"), "contra": r.get("contra"), "run": r.get("run", True),
                  "decisive_p": r.get("decisive_p"), "decisive_p_analytic": r.get("decisive_p_analytic"), "block_holm": hs.get(h), "block_holm_analytic": hsa.get(h),
                  "holm_all": ha.get(h), "holm_all_analytic": haa.get(h), "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r.get("decisive_p"), nt[fam[h]]), "program": C.sidak(r.get("decisive_p"), nt["PROGRAM"]),
                            "family_analytic": C.sidak(r.get("decisive_p_analytic"), nt[fam[h]]), "program_analytic": C.sidak(r.get("decisive_p_analytic"), nt["PROGRAM"])}}
        if "segment_verdicts" in r:
            out[h]["segments"] = r["segment_verdicts"]
    return {"ids": out, "n_trials": nt}


_KL = ("point", "mean", "lb95", "ub95", "se_cr1", "se_analytic", "p_h0", "p_mat", "p_h0_analytic", "p_mat_analytic", "p_ge_h0", "p_le_mat", "p_ge_h0_analytic",
       "p_le_mat_analytic", "p_le_h0", "p_ge_mat", "p_le_h0_analytic", "p_ge_mat_analytic", "G", "symbol_days", "n_flag", "n_other", "symbols", "exposed", "reference",
       "rate_exposed", "rate_reference", "decision_sides", "elevated_share", "rate_elevated", "rate_other", "days", "n", "mae_own", "mae_ref", "dm_t",
       "p_h0_analytic_cond_logit", "decisions", "all_decision_mean_saving_bp", "pass", "contra")


def _slim(x):
    if not isinstance(x, dict):
        return x
    if "A" in x and isinstance(x["A"], dict):
        o = {p: {k: x[p].get(k) for k in _KL if k in x[p]} for p in ("A", "B") if p in x}
        for p in ("A", "B"):
            if p in x:
                for sub in ("mh", "cond_logit", "mh_symbol_hour"):
                    if sub in x[p]:
                        o[p][sub] = x[p][sub]
                if "symbol_day_boot" in x[p]:
                    o[p]["symbol_day_boot"] = {k: x[p]["symbol_day_boot"].get(k) for k in ("lb95", "ub95", "p_h0", "p_mat")}
        return o
    return {k: (_slim(v) if isinstance(v, dict) else v) for k, v in x.items()}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    pr = C.load("premise.json")
    scale = pr["c_dchecks"]["touch_scale"]["ratio"]
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all data after the cutoff; Part A / Part B internal split (one regime, November-December 2026)",
              "fill_model": f"COSTAUD's queue-safe peg simulator; per-fill terms sized at the touch rule (x {scale:.3f}, D-SWEEP-RULE)"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra", "segments")},
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    t = R["TRT-SWEEP-SHARE"]
    p = t["primary"]
    v = V["ids"]["TRT-SWEEP-SHARE"]["verdict"]
    C.record("TRT-SWEEP-SHARE", "clean_holdout", v, base("TRT-SWEEP-SHARE") | {
        "primary": {k: p.get(k) for k in ("n", "rho", "partial", "rho_unit", "rho_day", "partial_unit", "partial_day", "p_perm", "rho_fisher_p_le_bar",
                                         "partial_fisher_p_le_0", "rho_p_decisive", "partial_p_decisive", "rho_contra", "partial_contra")},
        "holm_within": t["holm"], "rho_ok": t["rho_ok"], "partial_ok": t["partial_ok"], "decisive_p_iut": t.get("decisive_p_iut"), "describe": t["describe"],
        "arms": {k: (_slim(w) if k != "sessions" else w) for k, w in t["arms"].items()}},
        note=(f"SWEEP TRT-SWEEP-SHARE: {v}; Spearman of per-symbol sweep share A vs B {p['rho']:.3f} (unit p10 {p['rho_unit']['p10']:.3f}, day p10 {p['rho_day']['p10']:.3f}), "
              f"partial given Part A cost and tier {p['partial']:.3f} (unit p10 {p['partial_unit']['p10']:.3f}, day p10 {p['partial_day']['p10']:.3f}); n {p['n']} symbols"),
        data="data/research/sweep/res_trt.json", registry=reg)
    for h, what in (("MEC-SWEEP-LIQ", "FE markout difference (bp)"), ("MEC-AS1-CLUSTER", "MH odds ratio"), ("OSA-SWEEP-OWN", "MAE ratio"), ("MEC-SWEEP-D3", "MH rate ratio")):
        x = R[h]
        v = V["ids"][h]["verdict"]
        pa, pb = x["primary"]["A"], x["primary"]["B"]
        pt = "mean" if h == "MEC-SWEEP-LIQ" else "point"
        m = {"primary": _slim(x["primary"]), "arms": _slim(x.get("arms", {}))}
        for k in ("per_fill", "labelling", "touch_scale"):
            if k in x:
                m[k] = x[k]
        C.record(h, "clean_holdout", v, base(h) | m,
                 note=(f"SWEEP {h}: {v}; {what} A {pa.get(pt):.3f} [{pa.get('lb95'):.3f}, {pa.get('ub95'):.3f}], B {pb.get(pt):.3f} [{pb.get('lb95'):.3f}, {pb.get('ub95'):.3f}]"),
                 data=f"data/research/sweep/{FILES[h]}", registry=reg)
    x = R["MON-SWEEP-TAKE"]
    v = V["ids"]["MON-SWEEP-TAKE"]["verdict"]
    if x.get("run") is False:
        C.record("MON-SWEEP-TAKE", "clean_holdout", v, base("MON-SWEEP-TAKE") | {"run": False, "run_gate": x.get("run_gate"), "switch_symbols": x["switch_symbols"],
                                                                                 "rule_symbols": len(x["rule"]), "rule": x["rule"]},
                 note=f"SWEEP MON-SWEEP-TAKE: not run (premise gate): the Part A rule switches {len(x['switch_symbols'])} of {len(x['rule'])} crypto symbols; closed, not tested",
                 data="data/research/sweep/res_take.json", registry=reg)
    else:
        C.record("MON-SWEEP-TAKE", "clean_holdout", v, base("MON-SWEEP-TAKE") | {"primary": x["primary"], "arms": x.get("arms"), "switch_symbols": x["switch_symbols"]},
                 note=f"SWEEP MON-SWEEP-TAKE: {v}; Part B saving {x['primary']['B'].get('mean')}", data="data/research/sweep/res_take.json", registry=reg)
    C.record("D-SWEEP-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"],
                       "rb1": {k: {kk: w["pass"] for kk, w in pr[k]["checks"].items()} for k in ("a_execcost", "b_frame", "c_dchecks", "d_liq", "e_d3")},
                       "sweep_share": pr["b_frame"]["pooled_sweep_share_crypto"], "counts_by_tier_part": pr["b_frame"]["counts_by_tier_part"],
                       "touch_scale": pr["c_dchecks"]["touch_scale"], "liq_counts": pr["d_liq"]["counts"], "d3_counts": pr["e_d3"]["counts"],
                       "counts": {k: pr["f_counts"][k] for k in ("TRT-SWEEP-SHARE", "OSA-SWEEP-OWN", "MEC-AS1-CLUSTER")}, "take_counts": pr["f_counts"]["MON-SWEEP-TAKE"],
                       "power": pr["g_pilots"]["power"], "ip1": pr["g_pilots"]["ip1"]},
             note="SWEEP premise outputs: RB-1 reproductions (EXECCOST PEGFILL, flags, LIQCOST clusters, XVBASIS D3 states), D-SWEEP-RULE / D-LIQ-COV-PEG, counts, placebo pilots (descriptive placeholder verdict)",
             data="data/research/sweep/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
