"""D2SCOPE result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2scope.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2scope.record results <registration commit> <premise commit>

premise: descriptive row D-D2SCOPE-P (verdict inconclusive as a placeholder).
results: REP-D2FOMC-BN1H (llm_in_sample and clean_holdout), PH-D2-NFP-2020 (llm_in_sample), D-FOMCWIN-COST (descriptive), with
Sidak at ledger n_trials of FORECAST and PROGRAM and the programme Holm over the two decisive p as harsh readings. The later
read REP-D2FOMC-1H-L writes nothing today (d2scope.later.record after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of("DESKAUD", root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    P = {k: C.load(f"premise_{k}.json") for k in "abce"}
    pr = C.load("premise.json")
    C.record("D-D2SCOPE-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "DESKAUD", "all_pass": pr["all_pass"],
              "checks": pr["checks"], "calendar_counts": {k: v for k, v in P["a"].items() if k != "checks"},
              "rb1": {k: v for k, v in P["b"].items() if k != "checks"}, "null_power": {k: v for k, v in P["c"].items() if k != "checks"},
              "n_pins": P["e"]["n_pins"]},
             note="D2SCOPE premise outputs: FOMC calendar (16 / 12 / 16 / 4 per era, all 14:00 ET), bn1h units / meetings / pairs per era for the 15:00 ET bar (masked), Deribit 2020 NFP design (9 NFPs with a pair), RB-1 (RELGAP's FOMC statement-bar arm 3.16 / 5.98 / 1.73 / 1.59 and AUD-D2-RELHR 1.893 / 3.204 / 1.627 / 1.484 rebuilt to 1e-9 with RELGAP's code and d2scope's loader; D2GATE AUD-D2-TAIL-FOMC 13.858 / 8.000 from bins.parquet), PS-1(d) same-month placebo nulls with injected multipliers, IP-1 power, the later read's pins (descriptive placeholder verdict)",
             data="data/research/d2scope/premise.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD"}
    F = C.load("res_fomc.json")
    N = C.load("res_nfp.json")
    K = C.load("cost.json")
    pw = C.load("premise_c.json")["power"]
    hol = C.holm({"REP-D2FOMC-BN1H": F["llm_in_sample"]["decisive_p"], "PH-D2-NFP-2020": N["llm_in_sample"]["decisive_p"]})

    def sid(li):
        return {"family": C.sidak(li["decisive_p"], nt[fam]), "program": C.sidak(li["decisive_p"], nt["PROGRAM"]),
                "family_analytic": C.sidak(li["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(li["decisive_p_analytic"], nt["PROGRAM"])}

    li = F["llm_in_sample"]
    d = li["decision"]
    er = li["era_rr"]
    C.record("REP-D2FOMC-BN1H", "llm_in_sample", li["verdict"],
             common | {"rr": li["rr"], "era_rr": er, "p_cal": d["p_cal"], "p_low_cal": d["p_low_cal"], "era_clause_ok": d["era_clause_ok"],
                       "era_p_low_cal": d["era_p_low_cal"], "bootstrap": li["bootstrap"], "eras": li["eras"], "decisive_p": li["decisive_p"],
                       "decisive_p_analytic": li["decisive_p_analytic"], "sidak": sid(li), "programme_holm": hol.get("REP-D2FOMC-BN1H"),
                       "arms": {k: v for k, v in F["arms"].items() if k != "per_meeting"}, "overall": F["overall"],
                       "power_premise": pw["REP-D2FOMC-BN1H_IS"], "prior": C.PRIOR["REP-D2FOMC-BN1H"]},
             note=(f"D2SCOPE REP-D2FOMC-BN1H llm_in_sample: {li['verdict']}; 15:00 ET bar (+60 .. +120 min) on FOMC days, winsorised RR "
                   f"{li['rr']:.3f} (p_cal {d['p_cal']:.4f}, p_low {d['p_low_cal']:.4f}; bootstrap 90 % {li['bootstrap']['lb95']:.2f}-{li['bootstrap']['ub95']:.2f}); "
                   f"eras E1 {er['E1']:.3f} / E2 {er['E2']:.3f} / E3 {er['E3']:.3f}"),
             data="data/research/d2scope/res_fomc.json", registry=reg)
    ho = F["clean_holdout"]
    C.record("REP-D2FOMC-BN1H", "clean_holdout", ho["verdict"],
             common | {"rr": ho["rr"], "decision": ho["decision"], "bootstrap": ho["bootstrap"], "meetings": ho["meetings"], "overall": F["overall"],
                       "power_premise": pw["REP-D2FOMC-BN1H_HO"], "prior": C.PRIOR["REP-D2FOMC-BN1H"]},
             note=(f"D2SCOPE REP-D2FOMC-BN1H clean_holdout: {ho['verdict']}; 4 meetings, winsorised RR {ho['rr']:.3f} (p_cal {ho['decision']['p_cal']:.4f}, "
                   f"p_low {ho['decision']['p_low_cal']:.4f}); premise power 0.12 at RR 2 (IP-1: REP-D2FOMC-1H-L reads 2027)"),
             data="data/research/d2scope/res_fomc.json", registry=reg)
    ln = N["llm_in_sample"]
    C.record("PH-D2-NFP-2020", "llm_in_sample", ln["verdict"],
             common | {"rr": ln["rr"], "decision": ln["decision"], "bootstrap": ln["boot"], "releases": ln["releases"], "per_release": ln["per_release"],
                       "decisive_p": ln["decisive_p"], "decisive_p_analytic": ln["decisive_p_analytic"], "sidak": sid(ln),
                       "programme_holm": hol.get("PH-D2-NFP-2020"), "arms": {k: {kk: v.get(kk) for kk in ("rr", "boot", "releases")} for k, v in N["arms"].items()},
                       "post_hoc": True, "power_premise": pw["PH-D2-NFP-2020"], "prior": C.PRIOR["PH-D2-NFP-2020"]},
             note=(f"D2SCOPE PH-D2-NFP-2020 (post hoc, cap 0.03): {ln['verdict']}; Deribit BTC / ETH-PERPETUAL 2020 08:30 ET bar on NFP days, "
                   f"winsorised RR {ln['rr']:.3f} over {len(ln['releases'])} NFPs (p_cal {ln['decision']['p_cal']:.4f}, p_low {ln['decision']['p_low_cal']:.4f})"),
             data="data/research/d2scope/res_nfp.json", registry=reg)
    w = K["ws16"]["spec_a_zoo_ew"]
    C.record("D-FOMCWIN-COST", "pooled", "inconclusive",
             common | {"descriptive": True, "desk": K["desk"], "live": K["live"], "paper": K["paper"], "ws16": K["ws16"],
                       "clock_meetings_with_4h_slot_in_add90": K["clock"]["n"], "clock_meetings": K["clock"]["n_meetings"]},
             note=(f"D-FOMCWIN-COST: desk sessions in (t+30, t+90] since 2026-11-07: {sum(1 for r in K['desk']['in_windows'] if r['class'] == 'add90')}; "
                   f"live entries in add90 / add120: {sum(1 for r in K['live']['in_windows'] if r['class'] == 'add90')} / {sum(1 for r in K['live']['in_windows'] if r['class'] == 'add120')}; "
                   f"WS16 spec A 2021-26: {w['n_add90']} of {w['entries']} entries in add90, {w['n_add120']} in add120 (descriptive placeholder verdict)"),
             data="data/research/d2scope/cost.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
