"""EXECCOST verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.execcost.record verdicts|record <registration commit> <premise commit>

MEC-AS1-PEGFILL is the primary (raw). Secondaries MEC-AS1-DECAY, MEC-AS1-1M and MON-AS1-DELAY: Holm over the three decisive
p; a secondary supports only if it passes its own rule and its Holm-adjusted p < 0.05; it contradicts if its own fail
condition holds. Holm over all four ids and Sidak at ledger n_trials (each id's ledger family and PROGRAM, from origin's
ledger files) are reported, on the bootstrap p and on the analytic companion. Every sample is after the knowledge cutoff,
so each id writes one clean_holdout row (Part A / B inside the metrics); D-EXECCOST-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from ai_trader.research.execcost import common as C


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = C.load("res.json")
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
                  "segments": r.get("segment_verdicts") or r.get("segments"),
                  "sidak": {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                            "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _slim(d, keep=("mean", "R", "rho", "L", "lb95", "ub95", "rho_lb95", "rho_ub95", "L_lb95", "L_ub95", "se_cr1", "se_delta", "p_ge_h0", "p_le_mat",
                   "p_le_h0", "p_ge_mat", "p_le_rho_min", "p_ge_h0_analytic", "p_le_mat_analytic", "p_le_h0_analytic", "p_ge_mat_analytic",
                   "p_le_rho_min_analytic_fisher", "peak_h", "M", "G", "n", "days", "symbols", "symbol_days", "n_flag", "n_other", "decisions",
                   "fill_rate_base", "fill_rate_delayed", "mean3", "mean1", "pass", "contra")):
    if d is None:
        return None
    return {p: {k: d[p].get(k) for k in keep if k in d[p]} for p in ("A", "B") if p in d}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = C.load("res.json")
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all data after the cutoff (November-December 2026, one regime); Part A < 2026-12-03 <= Part B, internal split"}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra", "segments")},
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    f = R["MEC-AS1-PEGFILL"]
    v = V["ids"]["MEC-AS1-PEGFILL"]["verdict"]
    C.record("MEC-AS1-PEGFILL", "clean_holdout", v, base("MEC-AS1-PEGFILL") | {
        "source_survivor": "H-AS1", "primary": _slim(f["primary"]), "tiers": {k: {"parts": _slim(t["parts"]), "verdict": t["verdict"], "holm": t["holm"]} for k, t in f["tiers"].items()},
        "arms": {k: (_slim(a) if k != "raw_difference_h60" else a) for k, a in f["arms"].items()}, "share_fill_adv": f["share_fill_adv"],
        "cost_per_average_fill_bp": f["cost_per_average_fill_bp"], "material": f["material"], "half_spread_share_by_tier": f["half_spread_share_by_tier"]},
        note=(f"EXECCOST MEC-AS1-PEGFILL: {v}; symbol-day FE difference of 60 s post-fill markout (adverse-candle fills minus others) "
              f"A {f['primary']['A']['mean']:.3f} bp [ub {f['primary']['A']['ub95']:.3f}], B {f['primary']['B']['mean']:.3f} bp [ub {f['primary']['B']['ub95']:.3f}]; "
              f"adverse share {f['share_fill_adv']['A']:.3f} / {f['share_fill_adv']['B']:.3f}"),
        data="data/research/execcost/res.json", registry=reg)
    d = R["MEC-AS1-DECAY"]
    v = V["ids"]["MEC-AS1-DECAY"]["verdict"]
    C.record("MEC-AS1-DECAY", "clean_holdout", v, base("MEC-AS1-DECAY") | {
        "source_survivor": "H-AS1", "tierA": _slim(d["parts"]), "arms": {k: {"parts": _slim(a["parts"]), "verdict": a["verdict"], "holm_arms": a.get("holm_arms")} for k, a in d["arms"].items()}},
        note=(f"EXECCOST MEC-AS1-DECAY: {v}; Tier-A M(1800)/M(peak) A {d['parts']['A']['R']:.3f} (peak {d['parts']['A']['peak_h']} s), "
              f"B {d['parts']['B']['R']:.3f} (peak {d['parts']['B']['peak_h']} s)"),
        data="data/research/execcost/res.json", registry=reg)
    o = R["MEC-AS1-1M"]
    v = V["ids"]["MEC-AS1-1M"]["verdict"]
    C.record("MEC-AS1-1M", "clean_holdout", v, base("MEC-AS1-1M") | {
        "source_survivor": "H-AS1", "parts": _slim(o["parts"]), "arm_h60": _slim(o["arm_h60"]), "gate": o["gate"], "rv4_1m_arm": o["rv4_1m_arm"]},
        note=(f"EXECCOST MEC-AS1-1M: {v}; symbol-day Spearman(3 s h30, 1 m) A {o['parts']['A']['rho']:.3f} [lb {o['parts']['A']['rho_lb95']:.3f}], "
              f"B {o['parts']['B']['rho']:.3f} [lb {o['parts']['B']['rho_lb95']:.3f}]; level ratio {o['parts']['A']['L']:.2f} / {o['parts']['B']['L']:.2f}"),
        data="data/research/execcost/res.json", registry=reg)
    m = R["MON-AS1-DELAY"]
    v = V["ids"]["MON-AS1-DELAY"]["verdict"]
    C.record("MON-AS1-DELAY", "clean_holdout", v, base("MON-AS1-DELAY") | {
        "primary": _slim(m["primary"]), "all_decisions": m["all_decisions"],
        "arms": {k: (_slim(a) if k != "by_tier" else {t: _slim(x) for t, x in a.items()}) for k, a in m["arms"].items()}, "tier3a_eligible": False},
        note=(f"EXECCOST MON-AS1-DELAY: {v}; mean saving of a 30 s wait on affected decisions A {m['primary']['A']['mean']:.3f} bp [lb {m['primary']['A']['lb95']:.3f}], "
              f"B {m['primary']['B']['mean']:.3f} bp [lb {m['primary']['B']['lb95']:.3f}]"),
        data="data/research/execcost/res.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-EXECCOST-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"],
                       "rb1": {k: {c: x["pass"] for c, x in pr[k]["checks"].items()} for k in ("a_frozen_as1", "b_port", "c_lake", "d_costaud", "e_flow1m")},
                       "flag_counts": pr["d_costaud"]["flag_counts"], "projections": pr.get("projections")},
             note="EXECCOST premise outputs: RB-1 reproductions (H-AS1, COSTAUD peg table and rows, MICROREP tables), ports, counts, flow_1m mechanics, pilots (descriptive placeholder verdict)",
             data="data/research/execcost/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
