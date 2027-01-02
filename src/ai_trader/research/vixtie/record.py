"""VIXTIE result rows (block rules as registered, 42f753b).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.vixtie.record <registration commit> <premise commit>

D-VIXTIE-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-VIXTIE-ALT,
OSA-VIXTIE-TRIG and MEC-VIXTIE-BTC1H: llm_in_sample and clean_holdout rows with Holm within VIXTIE and Sidak at ledger
n_trials(FORECAST) and PROGRAM as harsh readings. The -L reads write nothing today (vixtie.later after their dates).
"""

from __future__ import annotations

import sys

from . import common as C


def main(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    R = C.load("res.json")
    a, c, d, e = P["a"], P["c"], P["d"], P["e"]
    C.record("D-VIXTIE-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.FAMILY, "all_pass": pr["all_pass"],
              "checks": pr["checks"], "clock": a["clock_nq_daily_vs_1h_end"], "panel": a["panel"], "days_by_state": a["days_by_state"],
              "state_change_share": a["state_change_share_registered_vs_prior_day"], "inversion_days": a["inversion_days"], "h1": a["h1"], "trig": a["trig"],
              "rb1": {k: v for k, v in P["b"].items() if k != "checks"}, "lines_alt": c["lines"], "lines_alt_z": c["z_arm"]["lines"],
              "max_size_alt": c["max_size_registered"], "max_size_alt_shift_only": c["max_size_shift_only"], "max_size_alt_z_shift_only": c["z_arm"]["max_size_shift_only"],
              "naive_pooled_simpson": c["naive_pooled_simpson"], "power_alt": c["power"], "lines_1h": d["lines"], "power_1h": d["power"],
              "lines_trig": e["lines"], "trig_planted_B": e["planted_B_nq_variance_drives"], "trig_planted_A": e["planted_A_vix_state_drives"], "pins": pr["pins"]},
             note=("VIXTIE premise outputs: 16:00 ET clock (NQ daily vs 1h median gap 1.7 bp); bn1h 7 coins complete 2021-01 .. 2026-12-27; VIX on disk; "
                   "point-in-time state (VIX close before the window's opening day); days top / bottom E1 165 / 168, E3 224 / 97, HO 39 / 50; RB-1 BTCNQ2 "
                   "0.234290 / 0.310879 and VIX arm 0.354507 / 0.222080, BTCEQ 0.537933 equal; z-slope split moves under a constant raw beta (t medians "
                   "+0.52 / +1.05 / +1.48; BTCNQ2 shift-only lines size 0.41) -> raw log-return slopes, lines 2.110 / -2.123 (size <= 0.053); naive pooled "
                   "regression 14.9 % / 12.4 % false -> within-era pool; TRIG ideation DM line false pass 29 % -> equal-accuracy lines 1.490 / -1.376 "
                   "(descriptive placeholder verdict)"),
             data="data/research/vixtie/premise.json", registry=registry)
    mu = R["multiplicity"]
    nt = mu["n_trials"]

    def common(hid, lines):
        return {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY, "prior": C.PRIOR[hid], "lines": lines,
                "holm_programme": mu["holm"][hid], "sidak": {"family": mu["sidak_family"][hid], "program": mu["sidak_program"][hid]}, "decisive_p": mu["p"][hid]}

    hid = "MEC-VIXTIE-ALT"
    A = R[hid]
    E, B, V = A["eth"], A["basket"], A["verdict"]
    z = A["arms"]["z_slope"]["eth"]
    bz = A["arms"]["BTC_bn_clock_seen"]
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common(hid, A["lines"]) | {"eth": {k: E[k] for k in ("E1", "E2", "E3", "POOL", "NAIVE")}, "basket": {k: B[k] for k in ("E1", "E3", "POOL")},
                                        "detail": A["detail"], "arms": A["arms"], "power_premise": c["power"]},
             note=(f"VIXTIE {hid} llm_in_sample: {V['llm_in_sample']}; ETH log-return beta to NQ_F (16:00 ET clock) top vs bottom VIX tercile: E1 "
                   f"{E['E1']['b_hi']:.3f} vs {E['E1']['b_lo']:.3f} (t {E['E1']['t']:.2f}), E3 {E['E3']['b_hi']:.3f} vs {E['E3']['b_lo']:.3f} (t {E['E3']['t']:.2f}); "
                   f"pooled diff {E['POOL']['diff']:+.3f}, t {E['POOL']['t']:.2f} (lines 2.110 / -2.123); basket pooled {B['POOL']['diff']:+.3f} (sign fails); "
                   f"z-slope arm pooled t {z['POOL']['t']:.2f} (E1 t {z['E1']['t']:.2f}) below its own line 3.205 - the vol-ratio artefact the premise found; "
                   f"BTC at the same clock (seen) z t {bz['z']['POOL']['t']:.2f} vs raw t {bz['raw']['POOL']['t']:.2f}; calibrated p {A['p_cal_IS']:.3f}; Holm 1.0; Sidak 1.0."),
             data="data/research/vixtie/res.json", registry=registry)
    H = E["HO"]
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common(hid, A["lines"]) | {"eth_HO": H, "basket_HO": B["HO"], "ho_alone": A["ho_alone"], "later_read": f"{hid}-L",
                                        "power_premise": {k: v["HO_pass"] for k, v in c["power"].items()}},
             note=(f"VIXTIE {hid} clean_holdout: {V['clean_holdout']}; 2026-07-01 .. 12-21: ETH {H['b_hi']:.3f} ({int(H['n_hi'])} top days) vs {H['b_lo']:.3f} "
                   f"({int(H['n_lo'])}), diff {H['diff']:+.3f}, t {H['t']:.2f} (lines 2.097 / -1.946); basket {B['HO']['diff']:+.3f}; premise HO power 0.09-0.12 "
                   f"at 0.10 (IP-1: {hid}-L reads calendar 2027)."),
             data="data/research/vixtie/res.json", registry=registry)
    hid = "OSA-VIXTIE-TRIG"
    T = R[hid]
    V, I, Ho = T["verdict"], T["IS"], T["HO"]
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common(hid, T["lines"]) | {"IS": I, "arms": T["arms"], "origins": T["origins"], "power_premise": e["planted_A_vix_state_drives"]["registered_pass"]},
             note=(f"VIXTIE {hid} llm_in_sample: {V['llm_in_sample']}; 78 monthly origins 2020-01 .. 2026-05, BTC_F's raw 20-row forward beta to NQ_F: MSE VIX "
                   f"state {I['mse_A']:.3f} vs NQ realised variance {I['mse_B']:.3f}, DM {I['dm']:.2f} (equal-accuracy lines 1.490 / -1.376); constant "
                   f"{T['arms']['constant']['mse']:.3f}; inversion / VVIX / VIX9D-ratio / BTC RV arms {T['arms']['inversion']['mse']:.3f} / "
                   f"{T['arms']['vvix_tercile']['mse']:.3f} / {T['arms']['vix9d_ratio_tercile']['mse']:.3f} / {T['arms']['btc_own_rv']['mse']:.3f}; premise power "
                   f"0.04 (disclosed); Holm 1.0; Sidak 1.0."),
             data="data/research/vixtie/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common(hid, T["lines"]) | {"HO": Ho},
             note=(f"VIXTIE {hid} clean_holdout: {V['clean_holdout']}; 5 origins 2026-07 .. 11: MSE A {Ho['mse_A']:.3f} vs B {Ho['mse_B']:.3f}, DM {Ho['dm']:.2f} "
                   f"(contra line -3.177); IS did not support, so the HO sign cannot support; no later read (power at size)."),
             data="data/research/vixtie/res.json", registry=registry)
    hid = "MEC-VIXTIE-BTC1H"
    G = R[hid]
    V, cI, cH = G["verdict"], G["cells"]["IS"], G["cells"]["HO"]
    zI = G["arms"]["z_slope"]["cells"]["IS"]
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common(hid, G["lines"]) | {"cells": cI, "detail": G["detail"], "arms": G["arms"], "power_premise": d["power"]},
             note=(f"VIXTIE {hid} llm_in_sample: {V['llm_in_sample']}; raw 1h BTC on NQ_F, top vs bottom VIX tercile 2024-08 .. 2026-06: cash "
                   f"{cI['cash']['b_hi']:.3f} vs {cI['cash']['b_lo']:.3f} (t {cI['cash']['t']:.2f}), Globex {cI['glob']['b_hi']:.3f} vs {cI['glob']['b_lo']:.3f} "
                   f"(t {cI['glob']['t']:.2f}); pooled diff {cI['POOL']['diff']:+.3f}, t {cI['POOL']['t']:.2f} (lines 1.855 / -1.789); z arm pooled t "
                   f"{zI['POOL']['t']:.2f}; calibrated p {G['p_cal_IS']:.3f}; Holm 1.0; Sidak 1.0."),
             data="data/research/vixtie/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common(hid, G["lines"]) | {"cells": cH, "ho_alone": G["ho_alone"], "later_read": f"{hid}-L"},
             note=(f"VIXTIE {hid} clean_holdout: {V['clean_holdout']}; 2026-07-01 .. 12-22: pooled diff {cH['POOL']['diff']:+.3f}, t {cH['POOL']['t']:.2f} "
                   f"(lines 1.897 / -1.792); premise HO power 0.18-0.48 at 0.10 (IP-1: {hid}-L reads 2027-01-04 .. 06-30)."),
             data="data/research/vixtie/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
