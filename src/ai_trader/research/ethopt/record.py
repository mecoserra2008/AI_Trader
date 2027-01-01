"""ETHOPT result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ethopt.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ethopt.record results <registration commit> <premise commit>

premise: descriptive row D-ETHOPT-P (verdict inconclusive as a placeholder; metrics.descriptive true).
results: MEC-IEV-ETH-CPI, MEC-IEV-ETH-NFP and MEC-IEV-ETH-FOMC (llm_in_sample and clean_holdout) with Holm within ETHOPT and
Sidak at ledger n_trials of OPTIONS and PROGRAM as harsh readings. The later reads write nothing today (ethopt.later.read after
2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C
from .premise import origin_ledger_root

PRIOR = {"MEC-IEV-ETH-CPI": 0.26, "MEC-IEV-ETH-NFP": 0.26, "MEC-IEV-ETH-FOMC": 0.03}


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials

    root = origin_ledger_root()
    fam = family_of(C.FAMILY, root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    P = {k: C.load(f"premise_{k}.json") for k in "abce"}
    pr = C.load("premise.json")
    a, b, c = P["a"], P["b"], P["c"]
    fz = {k: {s: v["usable"] for s, v in a["coverage"][k]["frozen"]["per_segment"].items()} for k in ("cpi", "nfp", "fomc")}
    C.record("D-ETHOPT-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "usable_events": fz, "fit_by_segment": a["fit_by_segment"],
              "strike_filter": a["strike_filter"], "event_fit_diag": a["event_fit_diag"],
              "rb1": {k: v for k, v in b.items() if k != "checks"}, "thr": c["thr"], "placebo": c["placebo"],
              "pseudo_power": c["pseudo_power"], "ho_power_b0.25": c["ho_power_b0.25"], "pins": P["e"]["pins"]},
             note=(f"ETHOPT premise outputs: O6F's w1 rebuilt for ETH on {a['rows_built']} days {a['first']} .. {a['last']} (ok IS "
                   f"{a['fit_by_segment']['IS']['ok_days']}, HO {a['fit_by_segment']['HO']['ok_days']}; every row from the OPTW2 surface "
                   f"fitted on options_eth); usable CPI {fz['cpi']}, NFP {fz['nfp']}, FOMC {fz['fomc']}; RB-1 OPTREL's 164 BTC lev and "
                   f"five re-priced days equal, ETH w1 equal to O6F's on 108 days; placebo size of the calibrated rule IS "
                   f"{c['placebo_size_pass']} (pass); HO power at a 0.25 log bump {c['ho_power_b0.25']} -> three later reads "
                   f"(descriptive placeholder verdict)"),
             data="data/research/ethopt/premise.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    R = C.load("res.json")
    pc = C.load("premise_c.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY}
    for hid, kind in C.KINDS.items():
        r = R[hid]
        P = r["primary"]
        V = r["verdict"]
        slim = {s: {k: v for k, v in P[s].items() if k != "events"} for s in P}
        p = V["decisive_p_IS"]
        sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
        seen = (" SEEN RE-TEST: O6F printed ETH's per-coin FOMC iev (IS +0.01 on 13 events, HO +0.58) before registration; "
                "priced 0.03; the clean test is MEC-IEV-ETH-FOMC-L." if kind == "fomc" else "")
        C.record(hid, "llm_in_sample", V["llm_in_sample"],
                 common | {"segment": slim["IS"], "per_event": [x for x in r["per_event"] if x["seg"] == "IS"], "decisive_p": p,
                           "holm_programme": R["holm_IS"][hid], "sidak": sid, "arms": r["arms"], "pooled_all_arm": R["pooled_all"],
                           "placebo_premise": {k: v for k, v in pc["placebo"].items() if k.startswith(kind)}, "prior": PRIOR[hid],
                           "seen_retest": kind == "fomc"},
                 note=(f"ETHOPT {hid} llm_in_sample: {V['llm_in_sample']}; mean lev = ln w1(D) - mean ln w1(matched) (ETH D+1 ATM total "
                       f"implied variance at 08:00 UTC, O6F's estimator on the OPTW2 fits of options_eth) on {P['IS']['n']} {kind.upper()} "
                       f"days 2024-11-21 .. 2026-06 (one regime): {P['IS']['mean']:.3f} (thr {P['IS']['thr']['pass_q95']:.3f} / fail "
                       f"{P['IS']['thr']['fail_q05']:.3f}); p_cal {p:.4g}; Holm {R['holm_IS'][hid]:.4g}.{seen}"),
                 data="data/research/ethopt/res.json", registry=reg)
        h = P["HO"]
        C.record(hid, "clean_holdout", V["clean_holdout"],
                 common | {"segment": slim["HO"], "per_event": [x for x in r["per_event"] if x["seg"] == "HO"], "p_cal": h.get("p_cal"),
                           "placebo_power_b0.25": pc["placebo"][f"{kind}_HO"]["b0.25"]["pass_rate"], "later_read": f"{hid}-L",
                           "prior": PRIOR[hid], "seen_retest": kind == "fomc"},
                 note=(f"ETHOPT {hid} clean_holdout: {V['clean_holdout']}; {h['n']} {kind.upper()} days 2026-07 .. 2026-12, mean lev "
                       f"{h['mean']:.3f} (thr {h['thr']['pass_q95']:.3f}); placebo power "
                       f"{pc['placebo'][f'{kind}_HO']['b0.25']['pass_rate']:.2f} at a 0.25 log bump (IP-1: {hid}-L reads 2027).{seen}"),
                 data="data/research/ethopt/res.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
