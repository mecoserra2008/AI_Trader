"""WKCARRY / TFLATE2 result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkcarry.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkcarry.record fut <registration commit> <premise commit>

premise: descriptive rows D-WKCARRY-0, D-FUTOPEN-QA (WKCARRY) and D-TFLATE2-0 (TFLATE2), verdict inconclusive as a placeholder.
fut: REP-SUNGAP-FUT's llm_in_sample row (both eras) and its clean_holdout row (void by the premise: inconclusive, run false),
with Sidak at ledger n_trials of its family and of PROGRAM (origin's ledger files) reported as harsh readings. The two later
reads write nothing today (wkcarry.later.record / tflate2.later.record after 2027-07-06).
"""

from __future__ import annotations

import sys

from ai_trader.research.wkcarry import common as C


def _ledger() -> tuple[dict, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of(C.FAMILY["REP-SUNGAP-FUT"], root=root)
    return {"family": fam}, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    from ai_trader.research.tflate2 import later as TL

    reg = C.origin_registry()
    P = {k: C.load(f"premise_{k}.json") for k in "abcdef"}
    pr = C.load("premise.json")
    b = P["b"]
    common = {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True}
    C.record("D-WKCARRY-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": pr["n_pins"],
                       "rb1_mec_tfwknd_gap": P["a"]["rows"], "counts": {g: {e: P["c"][g][e]["eligible"] for e in C.ERAS} for g in ("primary",) + tuple(C.ARMS)},
                       "weekend_removals": P["c"]["weekend_removals"], "null_sims": P["d"]["fut"], "tf_later_sims": P["d"]["tf_later"], "code_checks": P["e"]["checks"]},
             note="WKCARRY premise outputs: MEC-TFWKND-GAP rebuilt exactly (11.07x / 12.55x), counts, open-type screen, PS-1(d) null simulations and power, code checks, 21 later-read pins (descriptive placeholder verdict)",
             data="data/research/wkcarry/premise.json", registry=reg)
    es = b["es_nq"]
    tot = {c: {"mondays": sum(v["mondays"] for v in es[c].values()), "match": sum(v["mon_open_eq_sun18"] for v in es[c].values())} for c in es}
    pre = {c: {"mondays": sum(v["mondays"] for k, v in es[c].items() if k < "2025H2"), "match": sum(v["mon_open_eq_sun18"] for k, v in es[c].items() if k < "2025H2")} for c in es}
    rate = sum(v["match"] for v in tot.values()) / max(1, sum(v["mondays"] for v in tot.values()))
    C.record("D-FUTOPEN-QA", "pooled", "inconclusive",
             common | {"family": "data_quality", "result": "descriptive", "rate": rate,
                       "rate_text": f"ES + NQ Mondays 2024-08 .. 2026-12 whose daily open equals the Sunday 18:00 ET 1h open: {sum(v['match'] for v in tot.values())} / {sum(v['mondays'] for v in tot.values())}",
                       "before_2025H2": pre, "by_half": es, "proxy_valid_halves": b["proxy_valid_halves"], "proxy_broken_halves": b["proxy_broken_halves"],
                       "proxy_break": b["proxy_break"], "commodity_perp_range": b["commodity_perp_range"],
                       "open_type_flagged_years": {c: (v or {}).get("flagged_years") for c, v in b["open_type_screen"].items()},
                       "premise": "confirmed through 2025-06; broken from 2025-07 (holdout void)", "fix_class": "design (applied before registration)"},
             note="D-FUTOPEN-QA: the yfinance Monday-row open is the Sunday 18:00 ET Globex reopen on ES / NQ through 2025-06 (42 / 43 + 42 / 43) and not after (from 2025H2 about 9 / 65); the Friday close is the settlement before 2025-07 and mostly the 17:00 ET last after",
             data="data/research/wkcarry/premise_b.json", registry=reg)
    tp = TL.load("premise.json")
    T = {k: TL.load(f"premise_{k}.json") for k in "abcde"}
    C.record("D-TFLATE2-0", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "data_quality", "all_pass": tp["all_pass"],
              "checks": tp["checks"], "n_pins": tp["n_pins"], "rb1_tfsess": T["a"]["rows"], "rb1_premkt": {k: T["b"][k] for k in ("parent_rho", "rebuilt_rho", "later_path_rho", "parent_n")},
              "counts": {k: T["c"][k] for k in ("n_universe", "n_w1_eligible", "w1_median_n_pre", "holidays_2027")}, "power": {k: T["d"][k] for k in ("AUD-SIG-TFSESS-L", "TRT-TFPREMKT-L")},
              "null_sims": T["e"]["sims"]},
             note="TFLATE2 premise outputs: AUD-SIG-TFSESS 2.5004 / 2.0513 and TRT-TFPREMKT 0.4777 rebuilt exactly (and through the frozen later paths), W1 counts, power, PS-1(d) null simulations, 47 later-read pins (descriptive placeholder verdict)",
             data="data/research/tflate2/premise.json", registry=reg, programme=TL.PROGRAMME, version=TL.VERSION, cap=TL.CAP)


def fut(reg_commit: str, premise_commit: str) -> None:
    R = C.load("res_fut.json")
    reg = C.origin_registry()
    fam, nt = _ledger()
    li = R["llm_in_sample"]
    sid = {"family": C.sidak(li["decisive_p"], nt[fam["family"]]), "program": C.sidak(li["decisive_p"], nt["PROGRAM"]),
           "family_analytic": C.sidak(li["decisive_p_analytic"], nt[fam["family"]]), "program_analytic": C.sidak(li["decisive_p_analytic"], nt["PROGRAM"])}
    slim = {e: {k: x.get(k) for k in ("W", "lb95", "ub95", "p", "p_an", "se_an", "net", "net_lb95", "net_ub95", "p_net", "W_wd", "weeks", "eligible", "per_market",
                                      "flagged_years", "window", "verdict", "pass", "fail")} for e, x in R["eras"].items()}
    common = {"registered": reg_commit, "premise_commit": premise_commit, "family": C.FAMILY["REP-SUNGAP-FUT"], "ledger_family": fam["family"], "n_trials": nt}
    eA, eB = slim["A"], slim["B"]
    C.record("REP-SUNGAP-FUT", "llm_in_sample", li["verdict"],
             common | {"decisive_p": li["decisive_p"], "decisive_p_analytic": li["decisive_p_analytic"], "sidak": sid, "eras": slim, "arms": R["arms"]},
             note=(f"WKCARRY REP-SUNGAP-FUT llm_in_sample: {li['verdict']}; pooled commodity weekend gap W = {eA['W']:.2f} (lb95 {eA['lb95']:.2f}, net {eA['net']:.2f}) "
                   f"in 2005-2015 and {eB['W']:.2f} (lb95 {eB['lb95']:.2f}, net {eB['net']:.2f}) in 2016-2025H1 house hours; bar 4 (net 3)"),
             data="data/research/wkcarry/res_fut.json", registry=reg)
    ho = R["clean_holdout"]
    C.record("REP-SUNGAP-FUT", "clean_holdout", "inconclusive", common | {"run": False, "why": ho["why"], "window": ho["window"],
             "arms_exact_equity_1h": R["arms"]["es_nq_1h_exact"]},
             note="WKCARRY REP-SUNGAP-FUT clean_holdout: inconclusive, not run (void by D-FUTOPEN-QA: the yfinance Monday open is not the Sunday reopen after 2025-06); REP-SUNGAP-TF-L reads 2027 H1 on the perps",
             data="data/research/wkcarry/res_fut.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "fut": fut}[a[0]](a[1], a[2])
