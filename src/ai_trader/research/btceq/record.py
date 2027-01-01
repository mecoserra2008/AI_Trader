"""BTCEQ result rows (block rules as registered, 6e5c199).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.btceq.record <registration commit> <premise commit>

D-BTCEQ-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-BTCEQ-USHRS:
llm_in_sample and clean_holdout with Holm within BTCEQ and Sidak at ledger n_trials(FORECAST) and PROGRAM as harsh readings.
The later reads write nothing today (btceq.later after 2027-07-12 / 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C

KEEP = ("b1", "b2", "diff", "lb90", "ub90", "se", "t", "pass", "contra", "p_cal", "days", "n1", "n2", "b1_lb90", "b1_ub90", "b2_lb90", "b2_ub90")


def _slim(c: dict) -> dict:
    return {k: c[k] for k in KEEP if k in c}


def main(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    R = C.load("res.json")
    a, c, d = P["a"], P["c"], P["d"]
    C.record("D-BTCEQ-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "panel": a["panel"],
              "futures_qa": {f: {k: v for k, v in a["futures"][f].items() if k in ("raw_bars", "qa", "kept_bars", "cash_bars_per_nyse_day_by_dst", "share_nyse_days_with_6_cash_bars")} for f in a["futures"]},
              "rb1_cryeq_E3": P["b"]["E3"], "ps1d": {sg: {k: c[sg][k] for k in ("size_bare", "max_bare_size", "t_pass", "t_contra", "size_registered", "power", "worlds_per_config")} for sg in ("IS", "HO")},
              "corr_l": {k: d[k] for k in ("years", "ref_2019_2022_mean", "fisher_factor", "power_n250")}, "pins": pr["pins"]},
             note=("BTCEQ premise outputs: NQ_F / ES_F 1h QA = TFSESSX's (1,294 / 1,295 bars removed); six 10:00-15:00 ET cash bars on 99.8 % of "
                   "NYSE days in EDT and EST; usable days IS 422 / HO 109; RB-1 CRYEQ E3 D 0.40625 and q95 0.09375 equal; the bare day-cluster "
                   "rule passed 7.0-8.1 % on real-noise worlds -> studentized lines IS 1.903 / -1.664, HO 1.792 / -1.878 (sizes <= 0.054); "
                   "power IS 0.99 / HO 0.48 at 0.10 (later read); CORR-L reference 0.2367, Fisher factor 1.763 (descriptive placeholder verdict)"),
             data="data/research/btceq/premise.json", registry=registry)
    hid = "MEC-BTCEQ-USHRS"
    V, I, H = R["verdict"], R["segments"]["IS"], R["segments"]["HO"]
    mu = R["multiplicity"]
    nt = mu["n_trials"]
    common = {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY,
              "prior": C.PRIOR[hid], "lines": R["lines"]}
    arms = {k: (v if k in ("leave_one_month_out_IS", "beta_by_et_hour_IS") or v is None else
                ({sg: _slim(v[sg]) for sg in ("IS", "HO")} if "IS" in v and isinstance(v["IS"], dict) else _slim(v) | ({"n_stress_days": v["n_stress_days"]} if "n_stress_days" in v else {})))
            for k, v in R["arms"].items()}
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common | {"segment": _slim(I), "companion": I["companion"], "decisive_p": mu["p_decisive_IS"], "holm_programme": mu["holm_programme"],
                       "sidak": {"family": mu["sidak_family"], "program": mu["sidak_program"]}, "arms": arms,
                       "power_premise": c["IS"]["power"]},
             note=(f"BTCEQ {hid} llm_in_sample: {V['llm_in_sample']}; BTCUSDT 1h z on NQ_F 1h z, {I['days']} trade days 2024-08-15 .. 2026-06-30: "
                   f"b_cash {I['b1']:.3f} ({I['n1']} pairs), b_glob {I['b2']:.3f} ({I['n2']}), diff {I['diff']:+.4f} [{I['lb90']:+.4f}, {I['ub90']:+.4f}], "
                   f"t {I['t']:.2f} (lines {R['lines']['IS']['pass']:.3f} / {R['lines']['IS']['contra']:.3f}); correlation cash "
                   f"{I['companion']['cash']['corr']:.3f} vs Globex {I['companion']['glob']['corr']:.3f} with NQ variance 2.13 vs 0.51 (Forbes-Rigobon: "
                   f"correlation differs, slope does not); calibrated p {mu['p_decisive_IS']:.3f}; Sidak FORECAST / PROGRAM 1.0."),
             data="data/research/btceq/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common | {"segment": _slim(H), "companion": H["companion"], "power_premise": c["HO"]["power"], "later_read": f"{hid}-L"},
             note=(f"BTCEQ {hid} clean_holdout: {V['clean_holdout']}; {H['days']} trade days 2026-07-01 .. 12-22: b_cash {H['b1']:.3f}, b_glob "
                   f"{H['b2']:.3f}, diff {H['diff']:+.4f} [{H['lb90']:+.4f}, {H['ub90']:+.4f}], t {H['t']:.2f} < {R['lines']['HO']['contra']:.3f} "
                   f"(the registered contradiction: BTC's beta to NQ is higher overnight than in cash hours in the holdout); ES arm diff "
                   f"{R['arms']['ES_F|BTCUSDT']['HO']['diff']:+.3f} (t {R['arms']['ES_F|BTCUSDT']['HO']['t']:.2f}), ETH arm {R['arms']['NQ_F|ETHUSDT']['HO']['diff']:+.3f}; "
                   f"premise HO power 0.48 at 0.10 (IP-1: {hid}-L reads 2027H1)."),
             data="data/research/btceq/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
