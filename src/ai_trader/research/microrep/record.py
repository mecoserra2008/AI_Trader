"""MICROREP verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.microrep.record verdicts|record <registration commit> <premise commit>

REP-AS1-SPOT is the primary (raw). The secondaries REP-AS1-MID, REP-RV4-XV7, TRT-BASISSD and TRT-RV4HL: Holm over the four
decisive p; a secondary supports only if it passes its own rule and its Holm-adjusted p < 0.05; it contradicts if its own
fail condition holds. Holm over all five ids and Sidak at ledger n_trials (each id's family and PROGRAM, from origin's ledger
files) are reported, on the bootstrap / permutation p and on the analytic companion. Every sample is after the knowledge
cutoff, so each id writes one clean_holdout row (Part A / B inside the metrics); D-MICROREP-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.microrep import common as C


def _load_all() -> dict:
    a, x, b = C.load("res_as1.json"), C.load("res_xv.json"), C.load("res_basis.json")
    return {"REP-AS1-SPOT": a["REP-AS1-SPOT"], "REP-AS1-MID": a["REP-AS1-MID"], "REP-RV4-XV7": x["REP-RV4-XV7"], "TRT-RV4HL": x["TRT-RV4HL"],
            "TRT-BASISSD": b}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = _load_all()
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs = C.holm({h: R[h]["decisive_p"] for h in C.SECONDARIES})
    hsa = C.holm({h: R[h]["decisive_p_analytic"] for h in C.SECONDARIES})
    ha = C.holm({h: R[h]["decisive_p"] for h in R})
    haa = C.holm({h: R[h]["decisive_p_analytic"] for h in R})
    out = {}
    for h, r in R.items():
        if h == C.PRIMARY:
            v = r["verdict"]
        else:
            v = "supports" if (r["pass_"] and hs[h] is not None and hs[h] < 0.05) else "contradicts" if r["contra"] else "inconclusive"
        out[h] = {"verdict": v, "own_rule": r["verdict"], "pass": r["pass_"], "contra": r["contra"], "decisive_p": r["decisive_p"],
                  "decisive_p_analytic": r["decisive_p_analytic"], "block_holm": hs.get(h), "block_holm_analytic": hsa.get(h),
                  "holm_all": ha[h], "holm_all_analytic": haa[h], "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                            "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}}
        if "segment_verdicts" in r:
            out[h]["segments"] = r["segment_verdicts"]
    return {"ids": out, "n_trials": nt}


def _slim_as1(x: dict) -> dict:
    keep = ("mean", "se_cr1", "boot_sd", "lb95", "ub95", "p_gt", "p_gt_analytic", "p_lt_mat", "p_lt_mat_analytic", "material", "symbols", "symbol_days", "events",
            "pass", "contra")
    return {f"h{h}": {p: {k: x[f"h{h}"][p].get(k) for k in keep} for p in ("A", "B")} for h in (30, 60, 300)} | {
        "parent_statistic": {p: {k: x["parent_statistic"][p][k] for k in ("h30", "h60", "n_events")} for p in ("A", "B")},
        "n_symbols_t_gt2": x.get("n_symbols_t_gt2"), "n_symbols_t_lt_m2": x.get("n_symbols_t_lt_m2")}


def _slim_xv(x: dict) -> dict:
    keep = ("mean", "se_cr1", "lb95", "ub95", "p_gt", "p_gt_analytic", "p_lt_mat", "events", "coins", "median_R_unclipped", "share_R_ge_half", "median_abs_exc_bp",
            "pass", "contra")
    return {p: {k: x[p].get(k) for k in keep} for p in ("A", "B")}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True, "segment_note": "all data after the cutoff; Part A / Part B internal split"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra", "segments")},
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    s = R["REP-AS1-SPOT"]
    v = V["ids"]["REP-AS1-SPOT"]["verdict"]
    C.record("REP-AS1-SPOT", "clean_holdout", v, base("REP-AS1-SPOT") | {"source_survivor": "H-AS1", "book": "20 Bybit spot books", "stats": _slim_as1(s)},
             note=(f"MICROREP REP-AS1-SPOT: {v}; 30 s markout A {s['h30']['A']['mean']:.3f} bp [lb {s['h30']['A']['lb95']:.3f}], "
                   f"B {s['h30']['B']['mean']:.3f} bp [lb {s['h30']['B']['lb95']:.3f}]; events {s['h30']['A']['events']} / {s['h30']['B']['events']}"),
             data="data/research/microrep/res_as1.json", registry=reg)
    m = R["REP-AS1-MID"]
    v = V["ids"]["REP-AS1-MID"]["verdict"]
    ill = m["illiquid_arm"]
    C.record("REP-AS1-MID", "clean_holdout", v, base("REP-AS1-MID") | {"source_survivor": "H-AS1", "mid": _slim_as1(m["mid"]),
                                                                       "illiquid_arm": _slim_as1(ill) if not ill.get("empty") else None,
                                                                       "holm_tiers": m["holm_tiers"], "illiquid_arm_passes_after_holm": m["illiquid_arm_passes_after_holm"],
                                                                       "untiered_events_excluded": m["untiered_events_excluded"]},
             note=(f"MICROREP REP-AS1-MID: {v}; mid tier 30 s markout A {m['mid']['h30']['A']['mean']:.3f} bp, B {m['mid']['h30']['B']['mean']:.3f} bp; "
                   f"symbols {m['mid']['h30']['A']['symbols']} / {m['mid']['h30']['B']['symbols']}"),
             data="data/research/microrep/res_as1.json", registry=reg)
    x = R["REP-RV4-XV7"]
    v = V["ids"]["REP-RV4-XV7"]["verdict"]
    C.record("REP-RV4-XV7", "clean_holdout", v, base("REP-RV4-XV7") | {"source_survivor": "H-RV4", "pooled": _slim_xv(x["pooled"]),
                                                                       "venues": {k: _slim_xv(w) | {"verdict": w["verdict"], "holm": w["holm"], "passes_after_holm": w["passes_after_holm"]}
                                                                                  for k, w in x["venues"].items()},
                                                                       "binance_descriptive": _slim_xv(x["binance_descriptive"]), "parent_rule_arm": x["parent_rule_arm"]},
             note=(f"MICROREP REP-RV4-XV7: {v}; mean clipped 60-min closure A {x['pooled']['A']['mean']:.3f} [lb {x['pooled']['A']['lb95']:.3f}], "
                   f"B {x['pooled']['B']['mean']:.3f} [lb {x['pooled']['B']['lb95']:.3f}]; spikes {x['pooled']['A']['events']} / {x['pooled']['B']['events']}"),
             data="data/research/microrep/res_xv.json", registry=reg)
    b = R["TRT-BASISSD"]
    v = V["ids"]["TRT-BASISSD"]["verdict"]
    C.record("TRT-BASISSD", "clean_holdout", v, base("TRT-BASISSD") | {"test": b["test"], "n_tokens": b["n_tokens"], "snapshots": b["snapshots"],
                                                                       "median_sd_bp": b["median_sd_bp"], "flags_descriptive": b["flags_descriptive"],
                                                                       "tradfi_descriptive": b["tradfi_descriptive"]},
             note=(f"MICROREP TRT-BASISSD: {v}; partial Spearman of basis sd A vs B given turnover {b['test']['rho']:.3f}, p_perm {b['test']['p_perm']:.3g}, "
                   f"n {b['n_tokens']} tokens"),
             data="data/research/microrep/res_basis.json", registry=reg)
    h = R["TRT-RV4HL"]
    v = V["ids"]["TRT-RV4HL"]["verdict"]
    C.record("TRT-RV4HL", "clean_holdout", v, base("TRT-RV4HL") | {"test": h["test"], "xv7_venues_only_descriptive": h["xv7_venues_only_descriptive"],
                                                                   "venue_means": h["venue_means"]},
             note=f"MICROREP TRT-RV4HL: {v}; Spearman of pair closure A vs B {h['test']['rho']:.3f}, p_perm {h['test']['p_perm']:.3g}, n {h['test']['n']} pairs",
             data="data/research/microrep/res_xv.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-MICROREP-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"],
                       "rb1": {"H-AS1": {k: v["pass"] for k, v in pr["a_frozen_as1"]["checks"].items()}, "H-RV4": {k: v["pass"] for k, v in pr["b_frozen_rv4"]["checks"].items()},
                               "ports": {k: v["pass"] for k, v in pr["c_ports"]["checks"].items()}, "lake": {k: v["pass"] for k, v in pr["d_lake_pass"]["checks"].items()},
                               "H-TRT-BASIS": pr["g_basis"]["checks"]["H-TRT-BASIS rho rebuilt (n 41, 0.8965)"]["pass"]}},
             note="MICROREP premise outputs: RB-1 reproductions, ports, counts, tiers, xvenue scale checks, snapshot checks, pilots (descriptive placeholder verdict)",
             data="data/research/microrep/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
