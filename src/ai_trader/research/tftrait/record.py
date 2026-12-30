"""TFTRAIT verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tftrait.record verdicts|record <registration commit> <premise commit>

REP-TAILX-TF is the primary (its own rule, raw). The secondaries REP-VOV-TF, REP-SWEEP-TF and TRT-TFGAP: Holm over their
decisive p; a secondary supports only if it passes its own rule and its Holm-adjusted p is below its own level (0.05 for
REP-VOV-TF, 0.10 for REP-SWEEP-TF and TRT-TFGAP, whose own rules are lower-10 %-bound rules); it contradicts if its own fail
condition holds. Holm over all four and Sidak at ledger n_trials (each id's ledger family and PROGRAM, from origin's ledger
files) are reported on the decisive and on the analytic companion p. Every sample is after the knowledge cutoff, so each id
writes one clean_holdout row (Part A / B inside the metrics); D-TFTRAIT-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.tftrait import common as C

FILES = {"REP-TAILX-TF": "res_tailx.json", "REP-VOV-TF": "res_vov.json", "REP-SWEEP-TF": "res_sweep.json", "TRT-TFGAP": "res_gap.json"}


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
        else:
            v = "supports" if (r["pass_"] and hs[h] is not None and hs[h] < C.LEVEL[h]) else "contradicts" if r["contra"] else "inconclusive"
        out[h] = {"verdict": v, "own_rule": r.get("verdict"), "pass": r.get("pass_"), "contra": r.get("contra"),
                  "decisive_p": r.get("decisive_p"), "decisive_p_analytic": r.get("decisive_p_analytic"), "decisive_p_boot": r.get("decisive_p_boot"),
                  "block_holm": hs.get(h), "block_holm_analytic": hsa.get(h), "holm_all": ha.get(h), "holm_all_analytic": haa.get(h), "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r.get("decisive_p"), nt[fam[h]]), "program": C.sidak(r.get("decisive_p"), nt["PROGRAM"]),
                            "family_analytic": C.sidak(r.get("decisive_p_analytic"), nt[fam[h]]), "program_analytic": C.sidak(r.get("decisive_p_analytic"), nt["PROGRAM"])}}
        if "part_verdicts" in r:
            out[h]["parts"] = r["part_verdicts"]
    return {"ids": out, "n_trials": nt}


def _slim_parts(parts: dict) -> dict:
    keep = ("rows", "origins", "symbols", "mean", "mean_of_origin_means", "p_dm", "p_cluster", "decisive_p", "ub95_dm", "ub95_cluster", "p_boot_origin",
            "p_boot_symbol", "decisive_p_boot", "boot_origin_ci90", "boot_symbol_ci90", "pass", "contra", "obs", "exp_base", "exp_full", "quintile_ratio")
    return {p: {k: v.get(k) for k in keep if k in v} | {"dm_t_hln": v.get("dm", {}).get("t_hln"), "cluster_t": v.get("cluster", {}).get("t"),
                                                          "cluster_G": v.get("cluster", {}).get("G")} for p, v in parts.items()}


def _slim_trait(t: dict) -> dict:
    return {k: t.get(k) for k in ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "rule")}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = _load_all()
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all scored data after the cutoff (the premise found no eligible llm_in_sample unit); Part A / Part B internal split"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra", "parts")},
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "decisive_p_boot": o.get("decisive_p_boot"),
                         "block_holm": o["block_holm"], "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"],
                         "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    t = R["REP-TAILX-TF"]
    v = V["ids"]["REP-TAILX-TF"]["verdict"]
    pa, pb = t["primary"]["parts"].get("A", {}), t["primary"]["parts"].get("B", {})
    arms = {k: ({"pooled": _slim_parts({"P": a["pooled"]})["P"] if a.get("pooled") else None, "parts": _slim_parts(a.get("parts", {})), "verdict": a.get("verdict")}
                if isinstance(a, dict) and "parts" in a else a) for k, a in t["arms"].items()}
    po = t["primary"]["pooled"]
    C.record("REP-TAILX-TF", "clean_holdout", v, base("REP-TAILX-TF") | {"pooled": _slim_parts({"P": po})["P"], "parts": _slim_parts(t["primary"]["parts"]), "split": t["split"],
                                                                          "sign_both_parts": t.get("sign_both_parts"), "arms": arms},
             note=(f"TFTRAIT REP-TAILX-TF: {v}; mean log-score gain per symbol-origin {po.get('mean'):.4f} (DM p {po.get('p_dm'):.3g}, cluster p {po.get('p_cluster'):.3g}; "
                   f"{po.get('rows')} symbol-origins, {po.get('origins')} origins); Part A {pa.get('mean'):.4f}, Part B {pb.get('mean'):.4f}"),
             data="data/research/tftrait/res_tailx.json", registry=reg)
    x = R["REP-VOV-TF"]
    v = V["ids"]["REP-VOV-TF"]["verdict"]
    p = x["primary"]
    C.record("REP-VOV-TF", "clean_holdout", v, base("REP-VOV-TF") | {"primary": _slim_trait(p), "split": x["split"],
                                                                      "arms": {k: (_slim_trait(a) if isinstance(a, dict) and "rho" in a and "boot" in a else a) for k, a in x["arms"].items()}},
             note=f"TFTRAIT REP-VOV-TF: {v}; partial Spearman of the half-1 / half-2 bias residuals {p['rho']:.3f} (perm p {p['p_perm']:.3g}, boot p10 {p['boot']['p10']:.3f}), n {p['n']}",
             data="data/research/tftrait/res_vov.json", registry=reg)
    x = R["TRT-TFGAP"]
    v = V["ids"]["TRT-TFGAP"]["verdict"]
    p = x["primary"]
    C.record("TRT-TFGAP", "clean_holdout", v, base("TRT-TFGAP") | {"primary": _slim_trait(p), "split": x["split"],
                                                                    "arms": {k: (_slim_trait(a) if isinstance(a, dict) and "rho" in a and "boot" in a else a) for k, a in x["arms"].items()}},
             note=f"TFTRAIT TRT-TFGAP: {v}; partial Spearman of the US-open-bar mean |z| residuals {p['rho']:.3f} (boot p10 {p['boot']['p10']:.3f}, perm p {p['p_perm']:.3g}), n {p['n']}",
             data="data/research/tftrait/res_gap.json", registry=reg)
    x = R["REP-SWEEP-TF"]
    v = V["ids"]["REP-SWEEP-TF"]["verdict"]
    p = x["primary"]
    C.record("REP-SWEEP-TF", "clean_holdout", v, base("REP-SWEEP-TF") | {
        "primary": {k: p.get(k) for k in ("n", "rho", "partial", "rho_unit", "rho_day", "partial_unit", "partial_day", "p_perm", "rho_fisher", "partial_fisher",
                                         "rho_p_decisive", "partial_p_decisive", "rho_contra", "partial_contra")},
        "holm_within": x["holm"], "rho_ok": x["rho_ok"], "partial_ok": x["partial_ok"], "arms": x["arms"]},
        note=(f"TFTRAIT REP-SWEEP-TF: {v}; Spearman of per-symbol TradFi sweep share A vs B {p['rho']:.3f} (unit p10 {p['rho_unit']['p10']:.3f}, day p10 {p['rho_day']['p10']:.3f}), "
              f"partial given Part A cost and cash-hour fill share {p['partial']:.3f}; n {p['n']}"),
        data="data/research/tftrait/res_sweep.json", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "acdefh"}
    C.record("D-TFTRAIT-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "tailx_reproduction": parts["a"]["reproduction"], "w60": {k: parts["a"][k] for k in ("w60_gain_ratio_tgt30", "w60_gain_ratio_tgt7_vs_180_30", "w60_half_rule_met")},
                       "sweep_crypto_reproduction": parts["d"]["crypto_reproduction"], "qa": {k: parts["e"][k] for k in ("universe", "bars", "missing_hours", "filler_bars", "removed_bars", "n_dead_whole_sample")},
                       "counts": {"tailx": parts["f"]["tailx_split_candidates"], "vov_gap": parts["f"]["vov_gap_split"]}, "power": parts["h"]["tailx_power_pooled"], "power_parts": parts["h"]["tailx_power"], "later_read_power": parts["h"]["later_read_power"],
                       "trait_power": parts["h"]["trait_power"]},
             note="TFTRAIT premise outputs: RB-1 reproductions (H-TAILX-1, TRT-SIGBIAS, the house sigma, TRT-SWEEP-SHARE), D-TF-1H-QA and D-TAILX-W60 computed inside, counts, power (descriptive placeholder verdict)",
             data="data/research/tftrait/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
