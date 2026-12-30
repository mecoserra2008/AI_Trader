"""STRESSCORR verdicts, multiple testing, harsh readings and result rows (block rule as registered at 092a6a4).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.stresscorr.record verdicts|record <registration> <premise>

OSA-CORR-STRESS is the primary (its own rule, raw decisive p). Secondaries TRT-STRESSCORR and REP-CORRST-BN: Holm over the two
on their decisive p (the larger segment p); a secondary supports only if its own rule supports in both segments and its
Holm-adjusted p is below its level (TRT 0.10, REP 0.05); a segment row its own rule calls 'supports' is written 'inconclusive'
when the Holm condition fails; contradicts iff its own fail condition holds in a segment. Holm over all three and Sidak at
ledger n_trials (FORECAST, PROGRAM; origin's ledger files) are reported on the decisive and the analytic p.
"""

from __future__ import annotations

import sys

from ai_trader.research.stresscorr import common as C

FILES = {"OSA-CORR-STRESS": "res_osa.json", "TRT-STRESSCORR": "res_trt.json", "REP-CORRST-BN": "res_rep.json"}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = {h: C.load(f) for h, f in FILES.items()}
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs = C.holm({h: R[h]["decisive_p"] for h in C.SECONDARIES})
    hsa = C.holm({h: R[h]["decisive_p_analytic"] for h in C.SECONDARIES})
    ha = C.holm({h: R[h]["decisive_p"] for h in R})
    haa = C.holm({h: R[h]["decisive_p_analytic"] for h in R})
    out = {}
    for h, r in R.items():
        v = dict(r["verdicts"])
        if h != C.PRIMARY and not (hs[h] is not None and hs[h] < C.LEVEL[h]):
            v = {k: ("inconclusive" if x == "supports" else x) for k, x in v.items()}
        out[h] = {"verdicts": v, "own_rule": r["verdicts"], "decisive_p": r["decisive_p"], "decisive_p_analytic": r["decisive_p_analytic"],
                  "block_holm": hs.get(h), "block_holm_analytic": hsa.get(h), "holm_all": ha.get(h), "holm_all_analytic": haa.get(h), "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                            "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _osa_seg(x: dict) -> dict:
    keep = ("origins", "coin_origins", "mean_spearman_S", "mean_spearman_L", "misclass_L", "misclass_S", "misclass_reduction", "confusion_L",
            "confusion_S", "breakeven_switch_share", "pass", "fail")
    arms = {k: ({"test": {q: v["test"].get(q) for q in ("n_origins", "mean", "decisive_p", "p_hac", "ub95_boot", "ub95_hac")}} | {q: w for q, w in v.items() if q != "test"})
            if "test" in v else v for k, v in x["arms"].items()}
    return {k: x[k] for k in keep} | {"test": x["test"], "arms": arms}


def _slim(t: dict) -> dict:
    return {k: t.get(k) for k in ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "rule")}


def _trt_seg(x: dict) -> dict:
    return {"primary": _slim(x["primary"]), "halves": x["halves"], "n_units": len(x["units"]), "pass": x["pass"], "fail": x["fail"], "arms": x["arms"]}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = {h: C.load(f) for h, f in FILES.items()}
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True}
    seg_name = {"IS": "llm_in_sample", "HO": "clean_holdout"}
    for h in FILES:
        o, x = V["ids"][h], R[h]
        base = common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall": o["verdicts"]["overall"], "own_rule": o["own_rule"],
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "block_holm_analytic": o["block_holm_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}
        for seg in ("IS", "HO"):
            s = x["segments"][seg]
            if h == "OSA-CORR-STRESS":
                m = base | {"segment_verdict": o["verdicts"][seg], "segment": _osa_seg(s), "binance_arm": {k: {q: v[q] for q in ("test", "misclass_L", "misclass_S", "misclass_reduction",
                            "mean_spearman_S", "mean_spearman_L", "origins")} for k, v in x["binance_arm"].items()} if seg == "HO" else None}
                t = s["test"]
                note = (f"STRESSCORR {h} {seg_name[seg]}: {o['verdicts'][seg]} (overall {o['verdicts']['overall']}); mean per-origin Spearman gain of the 2,160 h "
                        f"stress-hour estimator over the live 720 h rule {t['mean']:+.4f} over {t['n_origins']} origins (block p {t['p_block_boot']:.3g}, HAC p {t['p_hac']:.3g}, "
                        f"ub95 {max(t['ub95_boot'], t['ub95_hac']):+.4f}); 0.7-cut misclassification {s['misclass_L']:.3f} -> {s['misclass_S']:.3f}")
            elif h == "TRT-STRESSCORR":
                m = base | {"segment_verdict": o["verdicts"][seg], "segment": _trt_seg(s), "binance_arm": x["binance_arm"] if seg == "HO" else None}
                p = s["primary"]
                note = (f"STRESSCORR {h} {seg_name[seg]}: {o['verdicts'][seg]} (overall {o['verdicts']['overall']}); u-space partial Spearman of the half-1 / half-2 "
                        f"stress-correlation residuals {p['rho']:.3f} (boot p10 {p['boot']['p10']:.3f}, perm p {p['p_perm']:.3g}), n {p['n']}")
            else:
                m = base | {"segment_verdict": o["verdicts"][seg], "segment": s}
                st = s["stat"]
                note = (f"STRESSCORR {h} {seg_name[seg]}: {o['verdicts'][seg]} (overall {o['verdicts']['overall']}); Binance share of non-btc_beta coins with next-720 h "
                        f"stress correlation > 0.7 {st['share']:.3f} (NW lb95 {st['lb95']:.3f}, boot p5 {s['boot']['lb05']:.3f}), {st['n']} rows / {st['origins']} origins")
            C.record(h, seg_name[seg], o["verdicts"][seg], m, note=note, data=f"data/research/stresscorr/{FILES[h]}", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdf"}
    C.record("D-STRESSCORR-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": len(pr["pins"]),
                       "reproductions": {"corr_cache": parts["b"]["corr_cache_summary"], "h_aud_corr": {s: {k: v["rebuilt"] for k, v in d.items()} for s, d in parts["b"]["h_aud_corr"].items()},
                                         "h_aud_corr_rows": parts["b"]["h_aud_corr_rows"], "builders": parts["b"]["builder_equivalence"], "stress_clock": parts["b"]["stress_clock"]},
                       "d_stress_hrs": {"bybit_haudcorr": parts["c"]["bybit"]["haudcorr_lake_btc"], "bybit_proxy_pilot": parts["c"]["bybit"]["pilot_reproduced"],
                                        "overlap": parts["c"]["bybit"]["overlap"], "coin_pairs": parts["c"]["bybit"]["coin_pairs"],
                                        "binance_clock_vs_bybit": parts["c"]["binance"]["clock_vs_bybit"]},
                       "panel_qa": {"by1h": parts["a"]["by1h"]["qa"], "bn1h": parts["a"]["bn1h"]["qa"], "bn1h_refresh_merge": parts["a"]["bn1h"]["refresh_merge"],
                                    "note": "overlaps D-BN1H-QA (run by another agent for VOVREP); computed independently here"},
                       "counts": {"osa": parts["c"]["osa_counts"], "rep": parts["d"]["rep_counts"], "trt_units": pr["trt_units"]},
                       "power": {k: parts["f"][k] for k in ("OSA-CORR-STRESS", "TRT-STRESSCORR", "REP-CORRST-BN")}},
             note="STRESSCORR premise outputs: RB-1 reproductions (live same-bet correlation, H-AUD-CORR exact), D-STRESS-HRS, panel QA, counts, power (descriptive placeholder verdict)",
             data="data/research/stresscorr/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
