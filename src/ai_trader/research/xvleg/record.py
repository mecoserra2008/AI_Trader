"""XVLEG verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xvleg.record verdicts|record <registration commit> <premise commit>

REP-RV4-LEG-3S is the primary (raw). The secondaries MEC-XV-ENTRY, TRT-BASISCTR-TF and MON-XV-NOCHASE: Holm over the three
decisive p; a secondary supports only if it passes its own rule and its Holm-adjusted p < 0.05; it contradicts if its own
fail condition holds. Holm over all four ids and Sidak at ledger n_trials (each id's family and PROGRAM, from origin's ledger
files) are reported, on the bootstrap / permutation p and on the analytic companion. Every sample is after the knowledge
cutoff, so each id writes one clean_holdout row (Part A / B inside the metrics); D-XVLEG-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.xvleg import common as C


def _load_all() -> dict:
    e = C.load("res_entry.json")
    return {"REP-RV4-LEG-3S": C.load("res_leg3s.json"), "MEC-XV-ENTRY": e["MEC-XV-ENTRY"], "TRT-BASISCTR-TF": C.load("res_tfctr.json"),
            "MON-XV-NOCHASE": e["MON-XV-NOCHASE"]}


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


_KL = ("mean", "se_cr1", "lb95", "ub95", "p_gt", "p_gt_analytic", "p_lt_mat", "p_lt_mat_analytic", "events", "G", "median_bp", "sd_bp", "share_S", "pass_mean", "pass", "contra")


def _slim(x: dict) -> dict:
    return {p: {k: x[p].get(k) for k in _KL if k in x[p]} for p in ("A", "B") if p in x} | {"verdict": x.get("verdict")}


def _slim_trait(x: dict) -> dict:
    return {k: x.get(k) for k in ("n", "rho", "p_perm", "p_fisher", "p_lt_rho_min_fisher", "fisher_lo90", "fisher_hi90", "pass", "contra", "verdict",
                                   "cross_symbol_sd_A", "median_within_sd_A", "per_symbol")}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all data after the cutoff; Part A / Part B internal split (one regime, November-December 2026)"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra", "segments")},
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    x = R["REP-RV4-LEG-3S"]
    a = x["arms"]
    v = V["ids"]["REP-RV4-LEG-3S"]["verdict"]
    C.record("REP-RV4-LEG-3S", "clean_holdout", v, base("REP-RV4-LEG-3S") | {
        "source_survivor": "H-RV4 / MEC-RV4-LEG", "primary": _slim(x["primary"]),
        "arms": {k: _slim(a[k]) for k in ("off_tape_pairs", "on_tape_pairs", "absolute_from_t", "absolute_tau", "perp_rich", "perp_cheap", "day_clusters",
                                          "excluding_tick_bound", "xaut_absolute")}
        | {"horizons": {str(h): _slim(w) for h, w in a["horizons"].items()}, "absolute_from_t_horizons": {str(h): _slim(w) for h, w in a["absolute_from_t_horizons"].items()},
           "per_pair_S": a["per_pair_S"], "per_pair_S_spearman": a["per_pair_S_spearman"], "per_pair_S_n": a["per_pair_S_n"]},
        "describe": x["describe"], "mechanics": x["mechanics"]},
        note=(f"XVLEG REP-RV4-LEG-3S: {v}; Binance-relative perp leg at 60 min from tau0 A {x['primary']['A']['mean']:.3f} bp [lb {x['primary']['A']['lb95']:.3f}] "
              f"S {x['primary']['A']['share_S']['S']}, B {x['primary']['B']['mean']:.3f} bp [lb {x['primary']['B']['lb95']:.3f}] S {x['primary']['B']['share_S']['S']}; "
              f"events {x['primary']['A']['events']} / {x['primary']['B']['events']}"),
        data="data/research/xvleg/res_leg3s.json", registry=reg)
    for h in ("MEC-XV-ENTRY", "MON-XV-NOCHASE"):
        x = R[h]
        v = V["ids"][h]["verdict"]
        arms = x["arms"]
        m = {"primary": _slim(x["primary"])} | {"arms": {k: (_slim(w) if "A" in w else {kk: (_slim(ww) if isinstance(ww, dict) and isinstance(ww.get("A"), dict) else ww)
                                                                                      for kk, ww in w.items()}) for k, w in arms.items()}}
        if h == "MEC-XV-ENTRY":
            m["counts"] = x["counts"]
        else:
            m["all_decisions"] = x["primary"]["all_decisions"]
            m["pass_all_decision"] = x["primary"]["pass_all_decision"]
        C.record(h, "clean_holdout", v, base(h) | m,
                 note=(f"XVLEG {h}: {v}; mean {'cost' if h == 'MEC-XV-ENTRY' else 'saving'} A {x['primary']['A']['mean']:.3f} bp [lb {x['primary']['A']['lb95']:.3f}], "
                       f"B {x['primary']['B']['mean']:.3f} bp [lb {x['primary']['B']['lb95']:.3f}]; adverse decisions {x['primary']['A']['events']} / {x['primary']['B']['events']}"),
                 data="data/research/xvleg/res_entry.json", registry=reg)
    b = R["TRT-BASISCTR-TF"]
    v = V["ids"]["TRT-BASISCTR-TF"]["verdict"]
    C.record("TRT-BASISCTR-TF", "clean_holdout", v, base("TRT-BASISCTR-TF") | {
        "primary": _slim_trait(b["primary"]), "arms": {k: _slim_trait(w) for k, w in b["arms"].items()}, "hours": b["hours"]},
        note=(f"XVLEG TRT-BASISCTR-TF: {v}; Spearman of per-symbol median hourly ln(mark / index) A vs B {b['primary']['rho']:.3f} "
              f"(Fisher lb90 {b['primary']['fisher_lo90']:.3f}), p_perm {b['primary']['p_perm']:.3g}, n {b['primary']['n']} symbols"),
        data="data/research/xvleg/res_tfctr.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-XVLEG-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"],
                       "rb1": {k: {kk: w["pass"] for kk, w in pr[k]["checks"].items()} for k in ("a_rv4", "b_lake3", "c_xv", "e_prices", "f_tf")},
                       "d_xv_coinc": pr["c_xv"]["d_xv_coinc"], "windows": pr["c_xv"]["windows"], "usable": pr["e_prices"]["usable"],
                       "tick_bound_pairs": pr["e_prices"]["tick_bound_pairs"], "power_leg": pr["e_prices"]["power_mean_rule"], "ip1": pr["h_pilots"]["ip1"]},
             note="XVLEG premise outputs: RB-1 reproductions (H-RV4 events, three lake pair-days, MEC-RV4-LEG's Bybit-spot row), D-XV-COINC copy, coverage, ticks, Binance proxy rule, TradFi join, pilots (descriptive placeholder verdict)",
             data="data/research/xvleg/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
