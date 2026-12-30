"""OPTREL result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrel.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrel.record results <registration commit> <premise commit>

premise: descriptive row D-OPTREL-P (verdict inconclusive as a placeholder; metrics.descriptive true).
results: MEC-IEV-NFP and MEC-IEV-CPI-ALL (llm_in_sample and clean_holdout) with Holm within OPTREL and Sidak at ledger n_trials
of OPTIONS and PROGRAM as harsh readings. The later reads write nothing today (optrel.later.read after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C
from .premise import origin_ledger_root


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
    fz = {k: {s: v["usable"] for s, v in a["coverage"][k]["frozen"]["per_segment"].items()} for k in ("nfp", "cpi")}
    C.record("D-OPTREL-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "usable_events": fz, "fit_by_segment": a["fit_by_segment"],
              "rb1": {k: v for k, v in b.items() if k not in ("checks", "rep24_matched_counts")}, "thr": c["thr"], "naive": c["naive"],
              "power": c["power"], "pins": P["e"]["pins"]},
             note=(f"OPTREL premise outputs: O6F's w1 rebuilt for {a['rows_built']:,} days 2020-01-01 .. {a['last']} (ok per year {a['ok_per_year']}); "
                   f"usable NFP {fz['nfp']}, CPI {fz['cpi']}; RB-1 O6F w1 on 384 days equal (max |dlog| {b['w1_max_abs_log_diff']}), REP-IEV-CPI 24 "
                   f"per-event lev reproduced exactly; naive bootstrap rule null pass rate up to {c['naive_max_pass_rate_IS']:.3f} IS (miscalibrated, "
                   f"calibrated rule registered); joint IS power NFP {c['power']['nfp_IS_joint_b0.2']:.2f} / {c['power']['nfp_IS_joint_b0.3']:.2f} at "
                   f"0.2 / 0.3 log bumps (descriptive placeholder verdict)"),
             data="data/research/optrel/premise.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    R = C.load("res.json")
    pw = C.load("premise_c.json")["power"]
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY}
    for hid, kind in C.KINDS.items():
        r = R[hid]
        P = r["primary"]
        V = r["verdict"]
        slim = {s: {k: v for k, v in P[s].items() if k != "events"} for s in P}
        p = V["decisive_p_IS"]
        sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
        eras = " / ".join(f"{P[e]['mean']:.3f} (n {P[e]['n']}, thr {P[e]['thr']['pass_q95']:.3f})" for e in C.IS_ERAS)
        C.record(hid, "llm_in_sample", V["llm_in_sample"],
                 common | {"segments": slim, "per_event": [x for x in r["per_event"] if x["seg"] in C.IS_ERAS + ("A2020",)],
                           "decisive_p": p, "holm_programme": R["holm_IS"][hid], "sidak": sid, "arms": r["arms"],
                           "pooled_cpi_nfp_arm": R["pooled_cpi_nfp"], "power_premise": {k: v for k, v in pw.items() if k.startswith(kind)},
                           "prior": C.PRIOR[hid]},
                 note=(f"OPTREL {hid} llm_in_sample: {V['llm_in_sample']}; mean lev = ln w1(D) - mean ln w1(matched) (D+1 ATM total implied "
                       f"variance at 08:00 UTC, O6F's estimator) on {kind.upper()} days, E1 / E2 / E3: {eras}; decisive p {p:.4g}; A2020 arm "
                       f"{P['A2020']['mean']:.3f} (n {P['A2020']['n']})"),
                 data="data/research/optrel/res.json", registry=reg)
        h = P["HO"]
        C.record(hid, "clean_holdout", V["clean_holdout"],
                 common | {"segment": {k: v for k, v in h.items()}, "per_event": [x for x in r["per_event"] if x["seg"] == "HO"],
                           "p_cal": h.get("p_cal"), "power_premise": {k: v for k, v in pw.items() if k.startswith(f"{kind}_HO")},
                           "later_read": f"{hid}-L", "prior": C.PRIOR[hid]},
                 note=(f"OPTREL {hid} clean_holdout: {V['clean_holdout']}; {h['n']} {kind.upper()} days 2026-07 .. 2026-12, mean lev "
                       f"{h['mean']:.3f} (thr {h['thr']['pass_q95']:.3f}); premise power {pw[f'{kind}_HO']['b0.2']:.2f} at a 0.2 log bump "
                       f"(IP-1: {hid}-L reads 2027)"),
                 data="data/research/optrel/res.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
