"""XVBASIS verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xvbasis.record verdicts|record <registration commit> <premise commit>

MEC-RV4-LEG is the primary (raw). The secondaries TRT-BASISCTR and REP-D3SE-XV: Holm over the two decisive p; a secondary
supports only if it passes its own rule and its Holm-adjusted p < 0.05; it contradicts if its own fail condition holds.
Holm over all three ids and Sidak at ledger n_trials (each id's family and PROGRAM, from origin's ledger files) are reported,
on the bootstrap / permutation p and on the analytic companion. Every sample is after the knowledge cutoff, so each id writes
one clean_holdout row (Part A / B inside the metrics); D-XVBASIS-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.xvbasis import common as C


def _load_all() -> dict:
    return {"MEC-RV4-LEG": C.load("res_leg.json"), "TRT-BASISCTR": C.load("res_ctr.json"), "REP-D3SE-XV": C.load("res_d3.json")["REP-D3SE-XV"]}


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


_KL = ("mean", "se_cr1", "lb95", "ub95", "p_gt", "p_gt_analytic", "p_lt_mat", "events", "median_bp", "G", "pass", "contra")
_KD = ("ratio_el", "lb95", "ub95", "p_le1", "jumps_el", "sum_mu_el", "elevated_bins", "valid_bins", "days", "ratio_non_el", "relative_risk",
       "calibration_el", "mh_rr", "mh_se_ln", "mh_p_gt1", "coins", "elevated_share", "pass", "fail_up")


def _slim_leg(x: dict) -> dict:
    return {p: {k: x[p].get(k) for k in _KL} for p in ("A", "B")} | {"verdict": x.get("verdict")}


def _slim_d3(x: dict) -> dict:
    if x.get("empty"):
        return {"empty": True}
    return {p: {k: x[p].get(k) for k in _KD} | {"delta_p_gt": x[p]["delta"].get("p_gt")} for p in ("A", "B")} | {"verdict": x.get("verdict")}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all data after the cutoff; Part A / Part B internal split"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra", "segments")},
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    x = R["MEC-RV4-LEG"]
    v = V["ids"]["MEC-RV4-LEG"]["verdict"]
    C.record("MEC-RV4-LEG", "clean_holdout", v, base("MEC-RV4-LEG") | {
        "source_survivor": "H-RV4 / REP-RV4-XV7", "pooled": _slim_leg(x["pooled"]),
        "venues": {k: _slim_leg(w) | {"holm": w["holm"], "passes_after_holm": w["passes_after_holm"], "share_S": w["share_S"], "share_S_abs": w["share_S_abs"],
                                      "absolute": _slim_leg(w["absolute"])} for k, w in x["venues"].items()},
        "absolute_arm": _slim_leg(x["absolute_arm"]), "consensus_ge2_arm": _slim_leg(x["consensus_ge2_arm"]),
        "horizons": {str(h): _slim_leg(w) for h, w in x["horizons"].items()}, "horizons_absolute": {str(h): _slim_leg(w) for h, w in x["horizons_absolute"].items()},
        "share_S": x["share_S"], "share_S_abs": x["share_S_abs"], "bybit_rich": _slim_leg(x["bybit_rich"]),
        "bybit_cheap": _slim_leg(x["bybit_cheap"]), "day_clusters": _slim_leg(x["day_clusters"]), "excluding_tick_bound": _slim_leg(x["excluding_tick_bound"]),
        "tick_bound_coins": x["tick_bound_coins"], "per_coin_S": x["per_coin_S"], "per_coin_S_spearman": x["per_coin_S_spearman"], "R_cost": x["R_cost"],
        "venue_leg": x["venue_leg"], "binance_descriptive": {k: _slim_leg(w) for k, w in x["binance_descriptive"].items()}, "mechanics": x["mechanics"]},
        note=(f"XVBASIS MEC-RV4-LEG: {v}; mean consensus-relative Bybit leg at 60 min A {x['pooled']['A']['mean']:.3f} bp [lb {x['pooled']['A']['lb95']:.3f}], "
              f"B {x['pooled']['B']['mean']:.3f} bp [lb {x['pooled']['B']['lb95']:.3f}]; absolute leg A {x['absolute_arm']['A']['mean']:.3f} / B {x['absolute_arm']['B']['mean']:.3f} bp; "
              f"Bybit share S A {x['share_S']['A']['S']:.3f}, B {x['share_S']['B']['S']:.3f}; "
              f"spikes {x['pooled']['A']['events']} / {x['pooled']['B']['events']}"),
        data="data/research/xvbasis/res_leg.json", registry=reg)
    b = R["TRT-BASISCTR"]
    v = V["ids"]["TRT-BASISCTR"]["verdict"]
    C.record("TRT-BASISCTR", "clean_holdout", v, base("TRT-BASISCTR") | {
        "test": b["test"], "mean_centre_arm": {k: b["mean_centre_arm"].get(k) for k in ("rho", "p_perm", "fisher_lo90", "p_gt_h0_fisher", "pass_rule", "contra_rule")},
        "n_tokens": b["n_tokens"], "snapshots": b["snapshots"], "centre_bp": b["centre_bp"], "flags_B_descriptive": b["flags_B_descriptive"],
        "tradfi_descriptive": b["tradfi_descriptive"], "basisprint_void_flag": b["basisprint_void_flag"]},
        note=(f"XVBASIS TRT-BASISCTR: {v}; partial Spearman of the median printed basis A vs B given turnover {b['test']['rho']:.3f} "
              f"(Fisher lb90 {b['test']['fisher_lo90']:.3f}), p_perm {b['test']['p_perm']:.3g}, n {b['n_tokens']} tokens"),
        data="data/research/xvbasis/res_ctr.json", registry=reg)
    d = C.load("res_d3.json")
    h = R["REP-D3SE-XV"]
    v = V["ids"]["REP-D3SE-XV"]["verdict"]
    C.record("REP-D3SE-XV", "clean_holdout", v, base("REP-D3SE-XV") | {
        "source_survivor": "H-AUD-D3 / H-REP-D3SE-BN", "hyperliquid": _slim_d3(h), "okx_arm": _slim_d3(d["okx_arm"]),
        "binance_descriptive": _slim_d3(d["binance_descriptive"]), "state_meta": d["meta"]},
        note=(f"XVBASIS REP-D3SE-XV: {v}; Hyperliquid R_el A {h['A']['ratio_el']:.3f} [{h['A']['lb95']:.3f}, {h['A']['ub95']:.3f}], "
              f"B {h['B']['ratio_el']:.3f} [{h['B']['lb95']:.3f}, {h['B']['ub95']:.3f}]; jumps in elevated bins {h['A']['jumps_el']} / {h['B']['jumps_el']}"),
        data="data/research/xvbasis/res_d3.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-XVBASIS-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"],
                       "rb1": {part: {k: w["pass"] for k, w in pr[part]["checks"].items()} for part in ("a_xv7", "b_basissd", "d_d3replay")},
                       "basisprint": {k: {kk: w.get(kk) for kk in ("matched", "median_abs_diff_bp", "share_within_1bp", "spearman", "pass")}
                                      for k, w in pr["c_basisprint"]["checks"].items()},
                       "tick_bp": pr["f_ticks"]["tick_bp"], "ip1": pr["h_pilots"]["ip1"]},
             note="XVBASIS premise outputs: RB-1 reproductions (XV7 spikes and closures, TRT-BASISSD 0.901, H-AUD-D3, live gate states), D-XS-BASISPRINT copy, coverage, ticks, pilots (descriptive placeholder verdict)",
             data="data/research/xvbasis/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
