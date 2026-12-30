"""RELGAP result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relgap.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relgap.record results <registration commit> <premise commit>

premise: descriptive rows D-RELGAP-P and D-RELCAL (verdict inconclusive as a placeholder).
results: MEC-RELGAP-ETF, AUD-D2-RELHR and MEC-REL0830-ES (llm_in_sample and clean_holdout rows), with Sidak at ledger n_trials of
FORECAST and PROGRAM (origin's ledger files) and the programme Holm over the three decisive p as harsh readings. The two later
reads write nothing today (relgap.later.record after their read dates).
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
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": "data_quality"}
    C.record("D-RELGAP-P", "pooled", "inconclusive",
             common | {"all_pass": pr["all_pass"], "checks": pr["checks"], "rb1": {k: v for k, v in P["b"].items() if k != "checks"},
                       "counts": {k: v for k, v in P["c"].items() if k != "checks"}, "null_power": {k: v for k, v in P["d"].items() if k != "checks"},
                       "n_pins": P["e"]["n_pins"]},
             note="RELGAP premise outputs: TFLONG G 2.260 / 4.340 / 4.884, D2GATE matching and AUD-D2-TAIL-0830 / -FOMC RR, TFSESSX panel and cash ratio rebuilt exactly; counts per era; PS-1(d) same-month placebo nulls with injected multipliers (registered rule calibrated on the placebo reference); later-read pins (descriptive placeholder verdict)",
             data="data/research/relgap/premise.json", registry=reg)
    a = P["a"]
    C.record("D-RELCAL", "pooled", "inconclusive",
             common | {"result": "descriptive", "checks": a["checks"], "nyse_day_counts": a["nyse_day_counts"], "holiday_releases": a["holiday_releases"],
                       "shutdown": a["shutdown"], "y2027": a["y2027"], "etf_coverage": a["etf_coverage"], "fut_coverage": a["fut_coverage"],
                       "known_lag_days": a["known_lag_days"], "hm": a["hm"], "range": a["range"]},
             note="D-RELCAL: events.parquet matches the data: CPI / NFP every row at 08:30 ET and FOMC at 14:00 ET (DST-correct UTC), schedule known before every release, NYSE-day counts equal the ideation's (CPI 35 / 30 / 11 / 6, NFP 35 / 29 / 10 / 6, FOMC 39 / 28 / 8 / 4), the October 2025 shutdown as published (CPI 2025-10-24, no November CPI, no October NFP, NFP 11-20 / 12-16), 1 CPI and 3 NFP on NYSE holidays, 2027: 12 + 12 (H1 6 + 6); every ETF has a row on every NYSE release morning",
             data="data/research/relgap/premise_a.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD"}
    R = {"MEC-RELGAP-ETF": C.load("res_etf.json"), "AUD-D2-RELHR": C.load("res_bn.json"), "MEC-REL0830-ES": C.load("res_es.json")}
    hol = C.holm({h: r["llm_in_sample"]["decisive_p"] for h, r in R.items()})
    pw = C.load("premise_d.json")
    power = {"MEC-RELGAP-ETF": pw["power_MEC-RELGAP-ETF_joint"], "AUD-D2-RELHR": pw["power_AUD-D2-RELHR_joint"],
             "MEC-REL0830-ES": pw["power_MEC-REL0830-ES_joint"]}
    stat = {"MEC-RELGAP-ETF": "Q", "AUD-D2-RELHR": "rr", "MEC-REL0830-ES": "rr"}
    is_keys = {"MEC-RELGAP-ETF": ("A", "B"), "AUD-D2-RELHR": ("E1", "E2", "E3"), "MEC-REL0830-ES": ("IS",)}
    for hid, r in R.items():
        li = r["llm_in_sample"]
        sid = {"family": C.sidak(li["decisive_p"], nt[fam]), "program": C.sidak(li["decisive_p"], nt["PROGRAM"]),
               "family_analytic": C.sidak(li["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(li["decisive_p_analytic"], nt["PROGRAM"])}
        segs = r["segments"]
        k = stat[hid]

        def fmt(s):
            x = segs[s]
            v = x.get(k)
            return f"{s} {v:.3f} (p_cal {x.get('p_cal') or float('nan'):.4f}, boot lb95 {x.get('lb95') or float('nan'):.3f} ub95 {x.get('ub95') or float('nan'):.3f})" if v is not None else f"{s} n/a"

        C.record(hid, "llm_in_sample", li["verdict"],
                 common | {"decisive_p": li["decisive_p"], "decisive_p_analytic": li["decisive_p_analytic"], "sidak": sid, "programme_holm": hol.get(hid),
                           "segments": {s: segs[s] for s in is_keys[hid]}, "gap_segment": segs.get("gap"), "arms": r.get("arms"), "overall": r["overall"],
                           "power_premise": power[hid], "prior": C.PRIOR[hid]},
                 note=f"RELGAP {hid} llm_in_sample: {li['verdict']}; " + "; ".join(fmt(s) for s in is_keys[hid]),
                 data=f"data/research/relgap/res_{ {'MEC-RELGAP-ETF': 'etf', 'AUD-D2-RELHR': 'bn', 'MEC-REL0830-ES': 'es'}[hid] }.json".replace(" ", ""), registry=reg)
        ho = segs["HO"]
        C.record(hid, "clean_holdout", r["clean_holdout"]["verdict"], common | {"holdout": ho, "overall": r["overall"], "prior": C.PRIOR[hid]},
                 note=f"RELGAP {hid} clean_holdout: {r['clean_holdout']['verdict']}; " + fmt("HO"),
                 data=f"data/research/relgap/res_{ {'MEC-RELGAP-ETF': 'etf', 'AUD-D2-RELHR': 'bn', 'MEC-REL0830-ES': 'es'}[hid] }.json".replace(" ", ""), registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
