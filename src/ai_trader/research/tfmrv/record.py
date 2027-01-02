"""TFMRV result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfmrv.record <registration commit> <premise commit>

D-TFM-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). OSA-TFM-YOUNG:
llm_in_sample and clean_holdout rows (Holm over the programme's one tested id = its own p; Sidak at ledger n_trials of
FORECAST and PROGRAM as harsh readings). OSA-TFM-YOUNG-L writes nothing today (tfmrv.later after 2027-07-12).
"""

from __future__ import annotations

import sys

from ai_trader.research.tfmrv import common as C


def _cell(c: dict) -> dict:
    keys = ("t", "dbar", "days", "rows", "coins", "coins_per_day", "ql_base", "ql_chal", "rel", "flip_hi", "flip_lo", "hi", "lo", "p_flip", "verdict")
    return {k: c.get(k) for k in keys}


def main(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    pr = C.load("premise.json")
    R = C.load("res.json")
    E1, E2 = pr["E1_equal_accuracy"], pr["E2_ideation_rule"]
    C.record("D-TFM-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "all_pass": pr["all_pass"], "checks": pr["checks"],
              "panel": pr["panel"], "rb1": pr["rb1"], "coverage": {k: pr["coverage"][k] for k in ("IS", "HO", "first_fit_monday", "IS_months", "HO_months")},
              "cost": pr["cost"], "libraries": pr["libraries"], "E1": E1, "E2": E2, "E3": pr["E3_power"], "lines_fixed": pr["lines_fixed"],
              "registered_rule_size_E1": pr["registered_rule_size_E1"], "pins": pr["pins"]},
             note=(f"TFMRV premise outputs: {pr['panel']['coins']} by1h-new coins; RB-1 exact (SIGHAR design rows and stored OSA-HAR1D-BYNEW rel); young-coin "
                   f"origins IS {pr['coverage']['IS']['rows']} / HO {pr['coverage']['HO']['rows']}; the ideation's permuted-feature line (q95 {E2['perm_t_q95']:.2f}) passes "
                   f"equal-accuracy worlds {100 * E2['false_pass_rate_on_E1']:.0f} % -> equal-accuracy lines IS {pr['lines_fixed']['IS'][0]:.3f} / {pr['lines_fixed']['IS'][1]:.3f}, "
                   f"HO {pr['lines_fixed']['HO'][0]:.3f} / {pr['lines_fixed']['HO'][1]:.3f} (descriptive placeholder verdict)"),
             data="data/research/tfmrv/premise.json", registry=registry)
    P, mu, tc = R["primary"], R["multiplicity"], R["training_cost"]
    arms = {k: {s: _cell(v[s]) for s in ("IS", "HO")} for k, v in R["arms"].items()}
    seeds = {k: {s: _cell(v[s]) for s in ("IS", "HO")} for k, v in R["seeds"].items()}
    cost = {k: v for k, v in tc.items() if k != "by_month"}
    base = {"registered": reg, "premise_commit": prem, "ledger_family": mu["ledger_family"], "n_trials": {"family": mu["n_family"], "program": mu["n_program"]},
            "prior": C.PRIOR["OSA-TFM-YOUNG"], "lines_fixed": pr["lines_fixed"], "seed_variance": R["seed_variance"], "seeds": seeds, "arms": arms,
            "assumptions": R["assumptions"], "training_cost": cost, "h1_full": R["verdict"]["h1_full"]}
    for seg, name in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        c = P[seg]
        lg, rg = arms["lgbm_vs_har"][seg], arms["ridge_vs_har"][seg]
        C.record("OSA-TFM-YOUNG", name, c["verdict"],
                 base | {"primary": _cell(c), "holm": c["p_flip"], "sidak": {"family": C.sidak(c["p_flip"], mu["n_family"]), "program": C.sidak(c["p_flip"], mu["n_program"])}},
                 note=(f"TFMRV OSA-TFM-YOUNG {name}: {c['verdict']}; QLIKE panel HAR {c['ql_base']:.4f} vs 5-seed transformer {c['ql_chal']:.4f} (rel {c['rel']:+.4f}); "
                       f"DM t {c['t']:.2f} (lines {c['hi']:.3f} / {c['lo']:.3f}); {c['rows']} rows, {c['coins']} coins, {c['days']} days; sign-flip p {c['p_flip']:.3f}; "
                       f"seed t range {R['seed_variance'][seg]['t_range'][0]:.2f} .. {R['seed_variance'][seg]['t_range'][1]:.2f}; arms vs panel HAR: LightGBM rel {lg['rel']:+.4f} "
                       f"(t {lg['t']:.2f}), ridge rel {rg['rel']:+.4f} (t {rg['t']:.2f}); training {tc['tfm_fits']} fits, {tc['tfm_train_sec_total'] / 60:.1f} CPU min"),
                 data="data/research/tfmrv/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
