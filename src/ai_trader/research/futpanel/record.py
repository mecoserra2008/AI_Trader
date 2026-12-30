"""FUTPANEL verdicts, Holm / Sidak readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.futpanel.record verdicts|record <registration commit> <premise commit>

Each tested id writes two rows: llm_in_sample and clean_holdout (the segment verdicts); the overall verdict is in both rows'
metrics. Holm (reported, not the verdict): over the four secondaries and over the programme's five ids, on each id's
decisive p (the larger of its two segments'; MON-FUTRV: its IS Newey-West p). Sidak at ledger.n_trials (the id's ledger
family and PROGRAM; origin's ledger files) on the decisive and analytic p. D-FUTPANEL-0 writes one pooled descriptive row.
The later reads are recorded by later.record at their read.
"""

from __future__ import annotations

import sys

from . import common as C

RES = {"OSA-FUTRV-AR": "res_rv.json", "TRT-FUTRV-HL": "res_hl.json", "REP-SIGBIAS-FUT": "res_sig.json", "OSA-FUTVOL-RANGE": "res_vol.json",
       "MON-FUTRV": "res_mon.json"}


def seg_p(hid: str, r: dict) -> dict:
    """{'IS': (decisive, analytic), 'HO': (decisive, analytic)}."""
    if hid == "OSA-FUTRV-AR":
        return {s: (r[f"primary_{s}"].get("decisive_p"), r[f"primary_{s}"].get("analytic_p")) for s in ("IS", "HO")}
    if hid in ("TRT-FUTRV-HL", "REP-SIGBIAS-FUT"):
        return {s: (r[f"rule_{s}"].get("decisive_p"), r[f"rule_{s}"].get("decisive_p_analytic")) for s in ("IS", "HO")}
    if hid == "OSA-FUTVOL-RANGE":
        return {s: (r["segments"][s].get("decisive_p"), r["segments"][s].get("analytic_p")) for s in ("IS", "HO")}
    return {s: (r[s].get("p_one"), r[s].get("p_one")) for s in ("IS", "HO")}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.origin_ledger_root()
    R = {h: C.load(f) for h, f in RES.items()}
    out = {"ids": {}}
    dec = {}
    fams = {}
    for h, r in R.items():
        sp = seg_p(h, r)
        fam = family_of(C.FAMILY[h], root=root)
        fams[fam] = fams.get(fam) or n_trials(fam, root=root)
        d = C.pmax(sp["IS"][0], sp["HO"][0]) if h != "MON-FUTRV" else sp["IS"][0]
        dec[h] = d
        out["ids"][h] = {"verdict": r["verdict"], "verdict_IS": r["verdict_IS"], "verdict_HO": r["verdict_HO"], "p": sp, "decisive_p_id": d, "ledger_family": fam}
    npg = n_trials("PROGRAM", root=root)
    out["n_trials"] = fams | {"PROGRAM": npg}
    out["holm_secondaries"] = C.holm({h: dec[h] for h in C.SECONDARY})
    out["holm_programme"] = C.holm(dec)
    for h, v in out["ids"].items():
        n = out["n_trials"][v["ledger_family"]]
        v["sidak"] = {s: {"family": C.sidak(v["p"][s][0], n), "program": C.sidak(v["p"][s][0], npg), "family_analytic": C.sidak(v["p"][s][1], n),
                          "program_analytic": C.sidak(v["p"][s][1], npg)} for s in ("IS", "HO")}
    return out


def _rv_slim(t: dict) -> dict:
    keep = ("n", "n_dates", "n_spreads", "mean_f_pooled", "mean_f_dates", "t_dk", "p_dk", "t_cluster", "p_cluster", "boot", "decisive_p", "analytic_p",
            "mspe_ratio", "mspe_ratio_lb95", "mspe_ratio_ub95", "verdict_pass")
    return {k: t.get(k) for k in keep}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    pr = C.load("premise.json")
    base = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "holm_secondaries": V["holm_secondaries"],
            "holm_programme": V["holm_programme"]}

    def rows(hid: str, mis: dict, mho: dict, note_is: str, note_ho: str, data: str, extra: dict | None = None):
        v = V["ids"][hid]
        com = base | {"family": C.FAMILY[hid], "ledger_family": v["ledger_family"], "overall_verdict": v["verdict"], "verdict_IS": v["verdict_IS"],
                      "verdict_HO": v["verdict_HO"]} | (extra or {})
        C.record(hid, "llm_in_sample", v["verdict_IS"], com | mis | {"decisive_p": v["p"]["IS"][0], "decisive_p_analytic": v["p"]["IS"][1], "sidak": v["sidak"]["IS"]},
                 note=note_is, data=data, registry=reg)
        C.record(hid, "clean_holdout", v["verdict_HO"], com | mho | {"decisive_p": v["p"]["HO"][0], "decisive_p_analytic": v["p"]["HO"][1], "sidak": v["sidak"]["HO"]},
                 note=note_ho, data=data, registry=reg)

    r = C.load("res_rv.json")
    pi, ph = r["primary_IS"], r["primary_HO"]
    arms = {a: {"IS": _rv_slim(x["IS"]), "HO": _rv_slim(x["HO"])} for a, x in r["arms"].items()}
    rows("OSA-FUTRV-AR", {"segment_def": f"origins {C.IS0} .. windows ending {C.IS1}", "primary": _rv_slim(pi), "breakeven": r["breakeven_IS"],
                          "per_spread": r["per_spread_IS"], "arms": arms, "holm_arms": r["holm_arms_IS"], "units": r["units"]},
         {"segment_def": f"origins {C.HO0} .. windows ending {C.DATA_END}", "primary": _rv_slim(ph), "breakeven": r["breakeven_HO"], "per_spread": r["per_spread_HO"],
          "holm_arms": r["holm_arms_HO"], "ho_units": r["ho_units"]},
         f"FUTPANEL OSA-FUTRV-AR IS: {r['verdict_IS']}; pooled Clark-West mean {pi['mean_f_pooled']:.3g} (DK t {pi['t_dk']}), decisive p {pi['decisive_p']}, MSPE ratio {pi['mspe_ratio']}; overall {r['verdict']}",
         f"FUTPANEL OSA-FUTRV-AR HO: {r['verdict_HO']}; pooled Clark-West mean {ph['mean_f_pooled']:.3g}, decisive p {ph['decisive_p']}, n {ph['n']}; overall {r['verdict']}; later read OSA-FUTRV-AR-L on or after {C.LATER_READ}",
         "data/research/futpanel/res_rv.json")
    for hid, f in (("TRT-FUTRV-HL", "res_hl.json"), ("REP-SIGBIAS-FUT", "res_sig.json")):
        x = C.load(f)
        slim = lambda t: {k: t.get(k) for k in ("n", "k", "rho", "partial", "n_markets", "boot_rho", "boot_partial", "fisher_partial", "boot_market_partial",  # noqa: E731
                                                  "boot_class_partial", "p_perm_partial")}
        rows(hid, {"test": slim(x["IS"]), "rule": x["rule_IS"], "arms": x["arms"], "n_units": len(x["units"])},
             {"test": slim(x["HO"]), "rule": x["rule_HO"], "n_units": len(x["ho_units"])},
             f"FUTPANEL {hid} IS: {x['verdict_IS']}; partial {x['IS'].get('partial')}, lb90 {x['rule_IS'].get('lb90')}, n {x['IS'].get('n')}; overall {x['verdict']}",
             f"FUTPANEL {hid} HO: {x['verdict_HO']}; partial {x['HO'].get('partial')}, decisive p {x['rule_HO'].get('decisive_p')}, n {x['HO'].get('n')}; overall {x['verdict']}; later read {hid}-L on or after {C.LATER_READ}",
             f"data/research/futpanel/{f}")
    x = C.load("res_vol.json")
    s_ = lambda o: {k: o[k] for k in ("GK_vs_CC", "GK_vs_V11", "arms", "per_group_GK_vs_CC", "pass", "contra")}  # noqa: E731
    i, h = x["segments"]["IS"], x["segments"]["HO"]
    rows("OSA-FUTVOL-RANGE", s_(i), s_(h),
         f"FUTPANEL OSA-FUTVOL-RANGE IS: {x['verdict_IS']}; QLIKE gain GK-HAR vs CC-HAR {i['GK_vs_CC']['gain']:.4f}, vs V11 {i['GK_vs_V11']['gain']:.4f}, decisive p {i['decisive_p']}; overall {x['verdict']}",
         f"FUTPANEL OSA-FUTVOL-RANGE HO: {x['verdict_HO']}; gain vs CC-HAR {h['GK_vs_CC']['gain']:.4f}, vs V11 {h['GK_vs_V11']['gain']:.4f}, decisive p {h['decisive_p']}; overall {x['verdict']}",
         "data/research/futpanel/res_vol.json", {"markets": x["markets"], "prior_rule": pr["e"]["vol_prior"]})
    x = C.load("res_mon.json")
    rows("MON-FUTRV", {"stats": x["IS"], "gross": x["gross_IS"], "breakeven_cost_multiple": x["breakeven_cost_multiple"], "at_1p5x_costs": x["IS_at_1p5x_costs"],
                       "book": x["book"]["IS"], "conditions": x["conditions"], "per_spread": x["per_spread"]},
         {"stats": x["HO"], "book": x["book"]["HO"], "conditions": x["conditions"]},
         f"FUTPANEL MON-FUTRV IS: {x['verdict_IS']}; net Sharpe {x['IS']['sharpe']}, NW p {x['IS']['p_one']}, break-even cost x{x['breakeven_cost_multiple']}, v1c+FUTRV minus v1c Sharpe {x['book']['IS']['sharpe_diff']}; overall {x['verdict']}",
         f"FUTPANEL MON-FUTRV HO: {x['verdict_HO']}; net mean {x['HO']['mean']}, Sharpe {x['HO']['sharpe']}; overall {x['verdict']}",
         "data/research/futpanel/res_mon.json", {"tier3a": bool(x["verdict"] == "supports"), "tier3a_eligible": True})
    C.record("D-FUTPANEL-0", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
              "rb1": {"futrv_list_mismatch": pr["a"]["futrv_list"]["mismatch"], "ohlc_dropped": pr["a"]["fut_ohlc"]["dropped"], "v11_sigma": pr["a"]["v11_sigma"],
                      "sigaud_reread": pr["a"]["sigaud_reread"]},
              "counts": {k: pr["c"][k] for k in ("n_rv_units", "origins_IS_total", "origins_HO_total", "n_pairs_all", "hl_units_IS", "hl_units_HO", "n_sig_units_IS",
                                                 "n_sig_units_HO", "n_vol_markets")},
              "feed": {k: pr["feed"][k] for k in ("max_abs_diff_frozen_dates", "roll_mismatch_total", "v11_sigma_max_rel_diff_frozen_dates", "ym_in_forward_raw")},
              "power": {k: pr["e"][k]["grid"] for k in ("rv", "hl", "sig", "vol")}, "vol_prior": pr["e"]["vol_prior"], "runtime": pr["f"]},
             note="FUTPANEL premise outputs: RB-1 reproductions (D-FUTRV-LIST, D-FUT-OHLC, V11 sigma, SIGAUD re-read), counts, forward feed, sanity, power (descriptive placeholder verdict)",
             data="data/research/futpanel/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
