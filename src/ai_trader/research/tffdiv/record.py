"""TFFDIV bookkeeping (added after the registration 893486a; not frozen): result rows via hypotheses.record (the registry read
from origin). Reads the premise's and the run's outputs; computes no new verdict statistic.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 \
        --name tffdiv -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffdiv.record <registered> <premise>

D-TFFDIV-P and D-COTR-STEP: one pooled descriptive row each (verdict inconclusive as a placeholder; metrics.descriptive true).
DIR-TFF-AMLF-NQ: one llm_in_sample and one clean_holdout row.
"""

from __future__ import annotations

import sys

from . import common as C

HID = "DIR-TFF-AMLF-NQ"
DATA = "data/raw/cftc/gpe5-46if.parquet (209742; 13874A arm); data/research/cotx/raw NQ_F (ES_F arm)"


def _slim(c: dict) -> dict:
    return {k: c.get(k) for k in ("n", "n_long", "n_short", "m", "sd", "t_hac", "pass", "contra") if k in c}


def rows(reg: str, prem: str) -> None:
    pr = C.load("premise.json")
    a, b, c, d = (C.load(f"premise_{k}.json") for k in "abcd")
    r = C.load("res.json")
    M = C.load("res_multiplicity.json")
    reg_o = C.origin_registry()
    nq = a["nq"]
    C.record("D-TFFDIV-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "DESKAUD",
              "checks": pr["checks"], "all_pass": pr["all_pass"], "nq_used": nq["used"], "nq_shutdown": nq["shutdown"],
              "join_2022": nq["join_2022"], "steps_placed": pr["steps_placed"], "nq_steps": nq["steps"], "roll_pattern": nq["roll_pattern"],
              "active_by_seg": nq["active_by_seg"], "rb1": {"btc_steps": b["btc_steps"]["exact"], "tffnq_counts": b["tffnq_counts"]["exact"],
                                                           "amtie_cells": b["amtie_cells"]["exact"], "cotr_is_fit": b["cotr_is_fit"]["exact"]},
              "lines": pr["lines"], "lines_later": pr["lines_later"], "power": pr["power"], "power_later": pr["power_later"],
              "size_bare": c["primary"]["size_bare"], "size_registered": c["primary"]["size_registered"]},
             note="D-TFFDIV-P descriptive: 17 / 17 checks; Nasdaq mini TFF continuous across the 2022 renaming (one code); one persistent "
                  "step (leveraged funds 2009-12-22, placed in the surrogates), no reclassification-like step; small quarterly roll pattern "
                  "(0.8 % of s's power near 13 weeks); RB-1 exact (TFFNQ's Bitcoin steps, counts, MEC-TFF-AMTIE cells; OSA-COTR-BTC IS fit); "
                  "bare HAC rule 2.7-15.0 % pooled false passes -> lines of the most conservative of four surrogate families "
                  "(descriptive placeholder verdict)",
             data=DATA, registry=reg_o)
    C.record("D-COTR-STEP", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "DESKAUD", **d},
             note=(f"D-COTR-STEP descriptive replay of OSA-COTR-BTC's recorded IS statistic (line {d['registered_IS_line']['pass']:.3f}): "
                   f"as recorded t {d['original']['t']:.3f} (n {d['original']['n']}); z156 restarted at 2021-11-02 / 2024-09-17 beta_c "
                   f"{d['z_reset']['beta_c']:+.4f}, t {d['z_reset']['t']:.3f} (n {d['z_reset']['n']}); step quarters dropped t "
                   f"{d['step_quarters_dropped']['t']:.3f} (n {d['step_quarters_dropped']['n']}): the recorded IS support is step-driven; "
                   "an SC-2 annotation is the desk's / user's call; no verdict changed"),
             data="data/raw/cftc/gpe5-46if.parquet (133741); data/research/cotx/raw BTC_F via tffbtc.data.btc_daily", registry=reg_o)
    cl, V, L, arms = r["cells"], r["verdict"], r["lines"], r["arms"]
    common = {"registered": reg, "premise_commit": prem, "family": C.FAMILY, "ledger_family": pr["family"]["ledger_family"],
              "n_trials": M["n_trials"], "holm_programme": M["holm_programme"][HID], "sidak_family": M["sidak_family"][HID],
              "sidak_program": M["sidak_program"][HID], "lines": L, "prior": C.PRIOR[HID], "tier3a": False,
              "tier3a_eligible": True}
    po, ho = cl["pooled"], cl["HO"]
    sd = arms["sides"]
    C.record(HID, "llm_in_sample", V["llm_in_sample"],
             common | {"cells": {k: _slim(cl[k]) for k in ("pooled", *C.PERIODS)}, "decisive_p": r["p_decisive_IS"],
                       "arms": {k: ({s: _slim(x) for s, x in v.items()} if isinstance(v, dict) and "pooled" in v else v) for k, v in arms.items()},
                       "cost_mean_active": r["cost_mean_active"]},
             note=(f"IS {V['llm_in_sample']}: pooled mean net {po['m']:+.3f} sd per active trade on {po['n']} ({po['n_long']} long / "
                   f"{po['n_short']} short; pass > {L['pooled']['pass']:.3f}, contra < {L['pooled']['contra']:.3f}); P1 {cl['P1']['m']:+.3f}, "
                   f"P2 {cl['P2']['m']:+.3f}, P3 {cl['P3']['m']:+.3f}, none below its line; longs {sd['long']['net_mean']:+.3f}, shorts "
                   f"{sd['short']['net_mean']:+.3f} against an all-report mean y {sd['all_reports_y_mean']:+.3f} (about half the mean is NQ's "
                   f"drift x the long tilt); ES arm {arms['es']['pooled']['m']:+.3f} (opposite sign); calibrated p {r['p_decisive_IS']:.3f}, "
                   f"Holm {M['holm_programme'][HID]:.3f}, Sidak 1.0 / 1.0"),
             data=DATA, registry=reg_o)
    C.record(HID, "clean_holdout", V["clean_holdout"],
             common | {"cells": {"HO": _slim(ho)}, "ho_window": r["ho_window"], "later_read": "DIR-TFF-AMLF-NQ-L"},
             note=(f"HO {V['clean_holdout']}: mean net {ho['m']:+.3f} on {ho['n']} active trades (all short; entries {r['ho_window'][0]} .. "
                   f"{r['ho_window'][1]}; lines {L['HO']['pass']:.3f} / {L['HO']['contra']:.3f}; the bare HAC t {ho['t_hac']:.2f} would have "
                   "passed, the calibrated line does not); premise HO power 0.14-0.17; the 2027-28 read DIR-TFF-AMLF-NQ-L decides out of sample"),
             data=DATA, registry=reg_o)


def main(argv: list[str]) -> int:
    reg, prem = (argv + ["", ""])[:2]
    rows(reg, prem)
    C.log("recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
