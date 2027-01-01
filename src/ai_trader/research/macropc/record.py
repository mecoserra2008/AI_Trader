"""MACROPC result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.macropc.record <registration commit> <premise commit>

D-MACROPC-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). OSA-MACROPCA-RV:
llm_in_sample and clean_holdout, Holm within MACROPC (one id) and Sidak at ledger n_trials(FORECAST) and PROGRAM as harsh
readings. The later read writes nothing today (macropc.later after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C


def _f(x, f="+.4f"):
    return format(x, f) if C.finite(x) else "nan"


def rows(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    pr = C.load("premise.json")
    R, MU = C.load("res.json"), C.load("res_multiplicity.json")
    a, b, c, d, e = pr["a"], pr["b"], pr["c"], pr["d"], pr["e"]
    C.record("D-MACROPC-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "DESKAUD",
              "all_pass": pr["all_pass"], "checks": pr["checks"], "n_files": a["n_files"], "n_used": a["n_used"],
              "excluded": a["excluded"], "alfred": a["alfred"], "panel": {k: a["panel"][k] for k in ("origins", "rows", "cols", "nan_cells_below_row0")},
              "transforms": b["choice"], "vif_max_all": b["vif_max_all"], "vif_max_reps": b["vif_max_reps"], "cond_all": b["cond_all"],
              "cond_reps": b["cond_reps"], "n_reps_is_end": b["n_reps_is_end"], "n_reps_per_origin": b["n_reps_per_origin"],
              "rb1_m1_stored_eval": c["m1_stored_eval"], "rb1_m1_rerun": {k: c["m1_rerun"][k] for k in ("common", "max_abs_diff", "n_diff")},
              "rb1_m1_key": c["m1_key"], "rb1_btc_daily": c["btc_daily_vs_cotr"], "rb1_cotr_origins": c["cotr_origins"],
              "rows": pr["rows"], "lines": d["lines"], "null_rule_rates": d["null_rule_rates"],
              "bare_sizes": {s: {"pass": d["detail"][s]["bare_size_pass"], "contra": d["detail"][s]["bare_size_contra"]} for s in ("pooled", "E1", "E2", "HO", "later")},
              "power": e["power"], "family_check": pr["family"], "pins": pr["pins"], "inputs": pr["inputs"]},
             note=(f"MACROPC premise outputs: 26 FRED files, 22 used (ICE HY / IG / BBB from 2023-12 and SP500 from 2016-12 cannot enter a "
                   f"2015 expanding window), every value dated after its period end; CPILFESL / PCEPILFE / UNRATE / SAHMREALTIME from the "
                   f"lake's ALFRED vintages; every series first-differenced by the ADF + KPSS rule; VIF max {b['vif_max_all']:.1f} -> "
                   f"{b['vif_max_reps']:.1f} after compression ({b['n_reps_is_end']} representatives at 2026-06); RB-1 macro_models m1's "
                   f"stored evaluation exact ({c['m1_stored_eval']['common']} leaves, max diff 0), OSA-COTR-BTC's daily series and 348 / 21 "
                   f"origins exact; lines pooled {d['lines']['pass']:.3f} / {d['lines']['contra']:.3f}; power IS "
                   f"{e['power']['0.3']['is_support']:.2f} at partial r 0.3, HO {e['power']['0.3']['ho_alone']:.2f} (descriptive placeholder verdict)"),
             data="data/research/macropc/premise.json", registry=registry)
    hid = "OSA-MACROPCA-RV"
    V, cl, L = R["verdict"], R["cells"], R["lines"]
    nt = MU["n_trials"]
    arms = {k: {"cells": {s: v["cells"][s] for s in v["cells"]}, **{kk: vv for kk, vv in v.items() if kk != "cells"}} for k, v in R["arms"].items()}
    common = {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY,
              "prior": C.PRIOR[hid], "lines": L}
    po, ho = cl["pooled"], cl["HO"]
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common | {"cells": {k: cl[k] for k in ("pooled", *C.ERAS)}, "decisive_p": R["p_decisive_IS"],
                       "holm_programme": MU["holm_programme"].get(hid), "sidak": {"family": MU["sidak_family"], "program": MU["sidak_program"]},
                       "arms": arms, "residual_checks": R["residual_checks"], "power_premise": e["power"]},
             note=(f"MACROPC {hid} llm_in_sample: {V['llm_in_sample']}; d = QLIKE(HAR) - QLIKE(HAR + 3 PCA factors), {po['n']} OOS months "
                   f"2017-01 .. 2026-06: mean {_f(po['d'])}, DM HAC t {_f(po['t'], '.2f')} vs lines {L['pass']:.3f} / {L['contra']:.3f}; "
                   f"E1 t {_f(cl['E1']['t'], '.2f')}, E2 t {_f(cl['E2']['t'], '.2f')}; calibrated p {_f(R['p_decisive_IS'], '.3f')}; "
                   f"Sidak FORECAST {_f(MU['sidak_family'], '.3f')} / PROGRAM {_f(MU['sidak_program'], '.3f')}."),
             data="data/research/macropc/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common | {"cell": ho, "decisive_p": R["p_decisive_HO"], "power_premise": e["power"], "later_read": f"{hid}-L"},
             note=(f"MACROPC {hid} clean_holdout: {V['clean_holdout']}; {ho['n']} months 2026-07 .. 2026-11: mean d {_f(ho['d'])}, t "
                   f"{_f(ho['t'], '.2f')} vs HO lines {L['ho_pass']:.3f} / {L['ho_contra']:.3f}; premise HO power "
                   f"{e['power']['0.3']['ho_alone']:.2f} at partial r 0.3; IP-1 {hid}-L reads calendar 2027."),
             data="data/research/macropc/res.json", registry=registry)


def main(argv: list[str]) -> int:
    rows(argv[0], argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
