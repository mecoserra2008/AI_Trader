"""REDATA result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.redata.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.redata.record results <registration commit> <premise commit>

premise: descriptive rows D-REDATA-P, D-SECT-VINTAGE and D-WICK-PATH (verdict inconclusive as a placeholder).
results: REP-SECT-BN and MEC-WICK-XR (llm_in_sample = the three IS eras by the intersection rule; clean_holdout = HO), with
Sidak at the ledger n_trials of the family and PROGRAM (origin's ledger files) and the programme Holm over the two decisive p.
"""

from __future__ import annotations

import sys

from ai_trader.research.redata import common as C


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of("DESKAUD", root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "data_quality"}
    d = P["d"]
    C.record("D-REDATA-P", "pooled", "inconclusive",
             common | {"all_pass": pr["all_pass"], "n_checks": pr["n_checks"], "checks": pr["checks"], "rb1": {k: v for k, v in P["c"].items() if k != "checks"},
                       "ps1d_sect": d["sect"], "ps1d_wick": d["wick"], "wick_null_discrete": d["wick_null_discrete"], "eth_arm_null": d["eth_arm"],
                       "power": d["power"], "ip1": d["ip1"], "n_pins": P["e"]["n_pins"]},
             note="REDATA premise outputs: H-AUD-SECT's Delta 0.053568 / 0.028360 and H-MEC-WICK's crypto arm counts rebuilt exactly with the frozen code; counts; PS-1(d) on simulated panels with the real BTC returns / presence / labels and on martingale paths with the real 5m vol path; IP-1 powers; pins (descriptive placeholder verdict)",
             data="data/research/redata/premise.json", registry=reg)
    a = P["a"]
    C.record("D-SECT-VINTAGE", "pooled", "inconclusive",
             common | {"result": "descriptive", "checks": a["checks"], "label_updated": a["label_updated"], "first_commit_date": a["first_commit_date"],
                       "sectors_yaml_commits": a["sectors_yaml_commits"], "unit_counts": a["unit_counts"], "first_bar_year_labelled": a["first_bar_year_labelled"],
                       "eras": a["eras"], "bn1h_unlabelled": a["bn1h_unlabelled"], "pit_label_rule": a["pit_label_rule"]},
             note="D-SECT-VINTAGE: one label vintage (config/sectors.yaml updated 2026-11-08, one commit 2026-11-15, no change since): no point-in-time label exists for any E1-E3 origin and for 18 of 21 HO origins; every REP-SECT-BN label is hindsight; narrative sectors (ai / rwa / infra) carry 7 / 11 / 22 / 24 % of eligible coin-origins (E1 / E2 / E3 / HO); the ideation's 30 / 44 / 69 / 70 counts any map key incl. BTCUSDT and 'other' (analysed labelled units 28 / 42 / 66 / 66)",
             data="data/research/redata/premise_a.json", registry=reg)
    b = P["b"]
    C.record("D-WICK-PATH", "pooled", "inconclusive",
             common | {"result": "descriptive", "checks": b["checks"], "definition": b["definition"], "btc_5m": b["btc_5m"], "eth_1m": b["eth_1m"],
                       "btc_units_k25": b["btc_units_k25"]},
             note="D-WICK-PATH: BTC 5m 682,771 bars 2020-04-01 .. 2026-09-27 17:30, no gap, no duplicate, OHLC consistent, known before the as_of; the 1h close equals the 5m close at the hour on 99.76 % of origins (max 0.13 %), 1h high / low = 5m max / min on 99.99 %; units 18,891 / 13,361 / 10,242 / 1,649 (E1 / E2 / E3 / HO) on 922 / 646 / 492 / 79 crossing days; ETH 1m (Binance spot) 80 missing minutes, 1h aligned exactly",
             data="data/research/redata/premise_b.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD"}
    rs, rw = C.load("res_sect.json"), C.load("res_wick.json")
    hol = C.holm({"REP-SECT-BN": rs["llm_in_sample"]["decisive_p"], "MEC-WICK-XR": rw["llm_in_sample"]["decisive_p"]})
    pw = C.load("premise_d.json")["power"]

    def sid(p):
        return {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}

    def fs(e, s):
        return f"{e} Delta {s['delta']:+.4f} (95 % one-sided {s['lb95']:+.4f} .. {s['ub95']:+.4f}, {s['origins']} origins, {s['pairs_within']} / {s['pairs_cross']} pairs) {s['verdict']}"

    seg = rs["segments"]
    li = rs["llm_in_sample"]
    C.record("REP-SECT-BN", "llm_in_sample", li["verdict"],
             common | {"segments": {e: seg[e] for e in C.SECT_IS}, "decisive_p": li["decisive_p"], "sidak": sid(li["decisive_p"]),
                       "programme_holm": hol.get("REP-SECT-BN"), "power_premise": {e: pw["REP-SECT-BN"][e] for e in C.SECT_IS}, "prior": C.PRIOR["REP-SECT-BN"],
                       "arms": {k: {e: v.get(e) for e in C.SECT_IS} for k, v in rs["arms"].items()}},
             note="REDATA REP-SECT-BN llm_in_sample: " + li["verdict"] + "; " + "; ".join(fs(e, seg[e]) for e in C.SECT_IS),
             data="data/research/redata/res_sect.json", registry=reg)
    h = seg["HO"]
    C.record("REP-SECT-BN", "clean_holdout", rs["clean_holdout"]["verdict"],
             common | {"segment": h, "decisive_p": rs["clean_holdout"]["decisive_p"], "sidak": sid(rs["clean_holdout"]["decisive_p"]),
                       "power_premise": pw["REP-SECT-BN"]["HO"], "prior": C.PRIOR["REP-SECT-BN"], "strict_both_support": rs["strict_both_support"],
                       "arms": {k: v.get("HO") for k, v in rs["arms"].items()}},
             note="REDATA REP-SECT-BN clean_holdout: " + fs("HO", h),
             data="data/research/redata/res_sect.json", registry=reg)
    k4 = rw["k4"]
    reg_h = f"h{C.WICK_OUT}"

    def fw(e):
        t = k4[e][reg_h]
        return f"{e} share {t['share']:.4f} vs martingale {t['null']:.4f}: excess {t['excess']:+.4f} (95 % one-sided {t['lb95']:+.4f} .. {t['ub95']:+.4f}; {t['n']} units, {t['days']} days) {t['verdict']}"

    li = rw["llm_in_sample"]
    C.record("MEC-WICK-XR", "llm_in_sample", li["verdict"],
             common | {"eras": {e: k4[e] for e in C.WICK_IS}, "decisive_p": li["decisive_p"], "sidak": sid(li["decisive_p"]),
                       "programme_holm": hol.get("MEC-WICK-XR"), "power_premise": {e: pw["MEC-WICK-XR"][e] for e in C.WICK_IS}, "prior": C.PRIOR["MEC-WICK-XR"],
                       "arms": {"k25": {e: rw["k25"][e] for e in C.WICK_IS}, "eth_1m": {e: rw["eth_1m"].get(e) for e in ("E2", "E3")}}},
             note="REDATA MEC-WICK-XR llm_in_sample (+15 min, k 4): " + li["verdict"] + "; " + "; ".join(fw(e) for e in C.WICK_IS),
             data="data/research/redata/res_wick.json", registry=reg)
    C.record("MEC-WICK-XR", "clean_holdout", rw["clean_holdout"]["verdict"],
             common | {"era": k4["HO"], "decisive_p": rw["clean_holdout"]["decisive_p"], "sidak": sid(rw["clean_holdout"]["decisive_p"]),
                       "power_premise": pw["MEC-WICK-XR"]["HO"], "prior": C.PRIOR["MEC-WICK-XR"], "strict_both_support": rw["strict_both_support"],
                       "arms": {"k25": rw["k25"]["HO"], "eth_1m": rw["eth_1m"].get("HO")}},
             note="REDATA MEC-WICK-XR clean_holdout (2026-07-01 .. 09-27): " + fw("HO"),
             data="data/research/redata/res_wick.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
