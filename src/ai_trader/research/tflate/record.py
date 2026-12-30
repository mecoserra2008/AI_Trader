"""TFLATE verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tflate.record verdicts|record <registration commit> <premise commit>

TRT-TFPREMKT is the primary (its own rule, raw). The secondary TRT-TFCLOSE supports only if it passes its own rule and its
Holm-adjusted p over the secondaries (one id, so its own p) is below 0.10; it contradicts if its own fail condition holds.
Holm over both ids and Sidak at ledger n_trials (FORECAST for the TRAIT label, and PROGRAM; origin's ledger files) are
reported on the decisive and on the analytic companion p. Every sample is after the knowledge cutoff, so each id writes one
clean_holdout row (TFTRAIT's halves inside the metrics); D-TFLATE-0 writes one pooled row. The four later reads write
nothing today (tflate.later.record after 2027-07-06).
"""

from __future__ import annotations

import sys

from ai_trader.research.tflate import common as C

FILES = {"TRT-TFPREMKT": "res_premkt.json", "TRT-TFCLOSE": "res_close.json"}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = {h: C.load(f) for h, f in FILES.items()}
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
        out[h] = {"verdict": v, "own_rule": r.get("verdict"), "pass": r.get("pass_"), "contra": r.get("contra"), "decisive_p": r.get("decisive_p"),
                  "decisive_p_analytic": r.get("decisive_p_analytic"), "block_holm": hs.get(h), "block_holm_analytic": hsa.get(h), "holm_all": ha.get(h),
                  "holm_all_analytic": haa.get(h), "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r.get("decisive_p"), nt[fam[h]]), "program": C.sidak(r.get("decisive_p"), nt["PROGRAM"]),
                            "family_analytic": C.sidak(r.get("decisive_p_analytic"), nt[fam[h]]), "program_analytic": C.sidak(r.get("decisive_p_analytic"), nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _slim(t: dict) -> dict:
    return {k: t.get(k) for k in ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "rule")}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = {h: C.load(f) for h, f in FILES.items()}
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True,
              "segment_note": "all data after the cutoff (no TradFi unit qualifies before it); TFTRAIT's halves 07-01 .. 10-15 / 10-16 .. 11-30"}
    for h, lab in (("TRT-TFPREMKT", "pre-market (06:00-09:00 ET) mean |z|"), ("TRT-TFCLOSE", "close-bar (15:00 ET) mean |z|")):
        o, x = V["ids"][h], R[h]
        p = x["primary"]
        arms = {k: (_slim(a) if isinstance(a, dict) and "rho" in a and "boot" in a else a) for k, a in x["arms"].items()}
        m = common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "verdict_rule": {k: o.get(k) for k in ("own_rule", "pass", "contra")},
                      "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                      "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"],
                      "primary": _slim(p), "halves": x["halves"], "arms": arms}
        C.record(h, "clean_holdout", o["verdict"], m,
                 note=f"TFLATE {h}: {o['verdict']}; partial Spearman of the half-1 / half-2 {lab} residuals {p['rho']:.3f} (boot p10 {p['boot']['p10']:.3f}, perm p {p['p_perm']:.3g}), n {p['n']}",
                 data=f"data/research/tflate/{FILES[h]}", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdeg"}
    C.record("D-TFLATE-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": pr["n_pins"],
                       "reproductions": {"tfgap": parts["a"]["gap"], "vov_tf": parts["a"]["vov"], "sessig_posthoc_exact": parts["b"]["posthoc_exact"],
                                         "sessig_parent_2026_ratio": parts["b"]["parent_2026_HO"].get("ratio")},
                       "lake30": {k: parts["d"][k] for k in ("klines_vs_lake", "overlap_tftrait", "w1_eligible_in_universe", "lake_first_bar_after_2026-11-01", "lake_december", "lake_last_bar")},
                       "counts": {k: parts["e"][k] for k in ("n_premkt", "n_close", "n_post_arm", "nyse")}, "power": parts["g"]},
             note="TFLATE premise outputs: RB-1 reproductions (TRT-TFGAP, REP-VOV-TF, SESSIG's pre-open hit rates), the 2026-27 session function, D-TF-LAKE30, counts, power (descriptive placeholder verdict)",
             data="data/research/tflate/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
