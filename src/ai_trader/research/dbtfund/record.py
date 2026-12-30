"""DBTFUND verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.dbtfund.record verdicts|record <registration commit> <premise commit>

REP-FCAP-DBT is the programme primary (raw p, its own STD rule). REP-FREAD-DBT is the only secondary, so its Holm over the
secondary set equals its raw decisive p. Holm over both ids and Sidak at ledger n_trials (each id's ledger family and
PROGRAM, from origin's ledger files) are reported on the decisive and on the analytic companion p, not the verdict. Each id
writes one llm_in_sample and one clean_holdout row (the registered segment verdicts); D-DBTFUND-0 writes one pooled row.
"""

from __future__ import annotations

import sys

from . import common as C

FILES = {"REP-FCAP-DBT": "res_fcap.json", "REP-FREAD-DBT": "res_fread.json"}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    R = {h: C.load(f) for h, f in FILES.items()}
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs = C.holm({h: R[h].get("decisive_p") for h in C.SECONDARIES})
    ha = C.holm({h: R[h].get("decisive_p") for h in R})
    haa = C.holm({h: R[h].get("decisive_p_analytic") for h in R})
    out = {}
    for h, r in R.items():
        out[h] = {"verdict": r["verdict"], "segment_verdicts": r["segment_verdicts"], "decisive_p": r.get("decisive_p"),
                  "decisive_p_analytic": r.get("decisive_p_analytic"), "block_holm": hs.get(h), "holm_all": ha.get(h), "holm_all_analytic": haa.get(h),
                  "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r.get("decisive_p"), nt[fam[h]]), "program": C.sidak(r.get("decisive_p"), nt["PROGRAM"]),
                            "family_analytic": C.sidak(r.get("decisive_p_analytic"), nt[fam[h]]),
                            "program_analytic": C.sidak(r.get("decisive_p_analytic"), nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _slim_fcap(p: dict) -> dict:
    return {k: p.get(k) for k in ("mean", "decisive_p", "p_boot", "p_dm", "ub95", "pass", "contra", "origins", "coin_origins", "brier_model", "brier_markov", "skill")} | {
        "dm_t_hln": p["dm"].get("t_hln"), "boot_lb95": p["boot"].get("lb95"), "boot_weeks": p["boot"].get("weeks"), "boot_se": p["boot"].get("se")}


def _slim_fread(t: dict, p: dict) -> dict:
    return {k: t.get(k) for k in ("n", "clusters", "median", "ratio_median", "ci90", "share_nonpositive_real", "p_reg", "p_opp", "lb95", "ub95")} | {
        "week_sign": t.get("week_sign"), "pass": p["pass"], "contra": p["contra"]}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall_verdict": o["verdict"], "segment_verdicts": o["segment_verdicts"],
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    f = C.load("res_fcap.json")
    arms = {"per_coin": {e: {s: {k: v[k] for k in ("origins", "mean_d", "skill")} | {"p_dm": v["dm"].get("p_gt"), "p_boot": v["boot"].get("p_gt")}
                                 for s, v in x.items()} for e, x in f["arms"]["per_coin"].items()},
            "sides": f["arms"]["sides"], "no_pin_rule_identical": f["arms"]["no_pin_rule_identical"], "price_features_deribit_bars": f["arms"]["price_features_deribit_bars"]}
    for seg, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        p = f["parts"][lab]
        C.record("REP-FCAP-DBT", seg, f["segment_verdicts"][seg], base("REP-FCAP-DBT") | {"part": _slim_fcap(p), "arms": arms if seg == "clean_holdout" else None,
                                                                                          "rows": f["rows"], "pinned_share": f["pinned_share"]},
                 note=(f"DBTFUND REP-FCAP-DBT {seg}: {f['segment_verdicts'][seg]} (overall {f['verdict']}); mean Brier gain of F1-lite over Markov per origin "
                       f"{p['mean']:.5f} (skill {p['skill'] * 100:.2f} %), week-bootstrap p {p['p_boot']:.3g}, HLN-DM p {p['p_dm']:.3g}, ub95 {p['ub95']:.5f}; "
                       f"{p['origins']} origins x 2 coins"),
                 data="data/research/dbtfund/res_fcap.json", registry=reg)
    r = C.load("res_fread.json")
    arms = {"24H_LAST": {s: {k: v.get(k) for k in ("n", "median", "ratio_median", "p_reg", "p_opp", "lb95")} for s, v in r["arms"]["24H_LAST"].items()},
            "per_coin": {e: {s: {k: v.get(k) for k in ("n", "median", "ratio_median", "p_reg")} for s, v in x.items()} for e, x in r["arms"]["per_coin"].items()},
            "by_decile": r["arms"]["by_decile"], "median_abs_ann_pct_last": r["arms"]["median_abs_ann_pct_last"], "counts": r["counts"]}
    for seg, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        t, p = r["tests"][lab], r["parts"][lab]
        rm = p.get("ratio_median")
        C.record("REP-FREAD-DBT", seg, r["segment_verdicts"][seg], base("REP-FREAD-DBT") | {"part": _slim_fread(t, p), "arms": arms if seg == "clean_holdout" else None},
                 note=(f"DBTFUND REP-FREAD-DBT {seg}: {r['segment_verdicts'][seg]} (overall {r['verdict']}); median realised 7 d / run-rate "
                       f"{rm if rm is None else round(rm, 3)} (ln {t.get('median')}), week-bootstrap p_reg {t.get('p_reg')}, n {t.get('n')}"),
                 data="data/research/dbtfund/res_fread.json", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in ("repro", "qa", "synth", "pilot", "pins")}
    C.record("D-DBTFUND-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "reproductions": {k: parts["repro"][k] for k in ("H-FCAP-2", "H-FCAP-2_rebuild", "H-REP-FREAD-BN", "H-AUD-FREAD")}
                       | {"H-REP-FCAP-BN": {k: v for k, v in parts["repro"]["H-REP-FCAP-BN"].items() if not k.startswith("week_boot")}},
                       "qa": {e: {k: parts["qa"]["entities"][e][k] for k in ("1h", "lake_8h_vs_1h_sum", "f8", "f8_vs_lake_8h_at_T_minus_1h", "pin_rule_marks",
                                                                              "zero_24h_states_descriptive", "deribit_1h_bars")} for e in C.ENTS},
                       "counts": {"fread": parts["qa"]["fread_counts"], "fcap": parts["qa"]["fcap_counts"]},
                       "power": {"fcap": parts["pilot"]["fcap_power"], "fread": parts["pilot"]["fread_power"]}},
             note="DBTFUND premise outputs: RB-1 reproductions (H-FCAP-2 walk and feature rebuild, H-REP-FCAP-BN, H-REP-FREAD-BN, H-AUD-FREAD), Deribit 8h values from the 1h prints, PIT, counts, pilot power (descriptive placeholder verdict)",
             data="data/research/dbtfund/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
