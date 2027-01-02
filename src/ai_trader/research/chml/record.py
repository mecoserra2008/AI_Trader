"""CHML bookkeeping (not frozen): record the run's verdicts and the descriptive premise row via hypotheses.record (registry read
from origin), and the multiplicity table.

    CHML_SCRATCH=<scratch> CHML_LEDGER_ROOT=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chml.record
"""

from __future__ import annotations

import sys

from . import common as C

HID = "OSA-CHML-R72"


def multiplicity(res: dict) -> dict:
    fam = C.ledger_family(C.FAMILY[HID])
    n_f = C.n_trials(fam)
    n_p = C.n_trials("PROGRAM")
    p = min(1.0, 2 * min(res["cells"]["IS"]["p_sup"], res["cells"]["IS"]["p_con"]))
    return {"ledger_family": fam, "n_family": n_f, "n_program": n_p, "p_two_sided_IS": p, "holm": p,
            "sidak_family": C.sidak(p, n_f), "sidak_program": C.sidak(p, n_p)}


def main(commits: dict) -> None:
    res, pr = C.load("res.json"), C.load("premise.json")
    reg = C.origin_registry()
    for h in (HID, "D-CHML-P"):
        assert h in reg, h
    mult = multiplicity(res)
    C.save("multiplicity.json", mult)
    base = {**commits, "prior": C.PRIOR[HID], "multiplicity": mult, "tier3a": False, "lines": {s: {k: pr["nulls"][s]["lines"][k] for k in ("lo", "hi", "centre_rw")} for s in ("IS", "HO")}}
    arms = res["arms"]
    for seg, g in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        C.record(HID, seg, res["verdicts"][seg],
                 {**base, "cell": res["cells"][g], "chosen": res["chosen"], "eras": arms["eras"] if g == "IS" else {"HO": arms["eras"]["HO"]},
                  "families": {f: arms["families"][f][g] for f in C.FAMILIES}, "mlp_seeds": arms["mlp_seeds"][g], "lgbm_seeds": arms["lgbm_seeds"][g],
                  "by_side": {s: arms["by_side"][s][g] for s in ("long", "short")}, "side_baseline": {k: arms["side_baseline"][k][g] for k in arms["side_baseline"]},
                  "fixed_horizon": arms["fixed_horizon"][g], "hedged": arms["hedged"][g], "calibration": arms["calibration"][g]},
                 note="CHML: purged yearly walk-forward (logistic / ridge / LightGBM / MLP chosen inside the fold) vs a logistic on the M_* score; "
                      "log-loss gain t vs the widest of three no-signal pipeline families (RW-centred)", data="EDGE20 frozen bn stream; bn1h; Binance funding / OI; CHREST zones")
    C.record("D-CHML-P", "llm_in_sample", "inconclusive",
             {"result": "descriptive", "checks": pr["checks"], "all_pass": pr["all_pass"], "lines": base["lines"], "power": pr["power"],
              "power_haircut": pr["power_haircut"], "ps1d": pr["ps1d"], "miscalibration_N1_only_rule": pr["miscalibration_N1_only_rule"],
              "timing": pr["timing"], "rb1": pr["rb1_summary"], "prior": None, **commits},
             note="CHML premise (descriptive; verdict a placeholder)", data="EDGE20 frozen bn stream; CHMOM / CHREST stored cells")


if __name__ == "__main__":
    kv = dict(a.split("=", 1) for a in sys.argv[1:])
    main(kv)
