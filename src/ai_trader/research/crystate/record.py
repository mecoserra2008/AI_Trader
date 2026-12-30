"""CRYSTATE record step (bookkeeping; the registered statistic is crystate.run's, frozen at the XCOUP premise commit 3b6b9af).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crystate.record

Two rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
MEC-CRYEQ-UPSTATE llm_in_sample / clean_holdout. The clean_holdout verdict is recorded exactly as the registered rule gives it; its
degenerate interval (2 low-state days in one episode) is disclosed in the row and the report.
"""

from __future__ import annotations

from ai_trader.research.xcoup import common as C

DATA = "data/research/crystate/res_state.json; data/research/xcoup/premise.json; research/reports/crystate_2026-12-30.md"
COMMITS = {"premise_commit": "3b6b9af", "registered_commit": "7096047", "ledger_commit": "18d98ce"}


def main() -> list[dict]:
    r = C.load("res_state.json", out=C.OUT_S)
    pd = C.load("premise_d.json")
    vd = r["verdicts"]
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": "CRYSTATE", **COMMITS, "kind": "mechanical", "prior": C.PRIOR["MEC-CRYEQ-UPSTATE"], "family": "DESKAUD",
            "ledger_family": "FORECAST", "n_trials": {"FORECAST": vd["n_FORECAST"], "PROGRAM": vd["n_PROGRAM"]}, "holm": vd["holm"]["MEC-CRYEQ-UPSTATE"],
            "sidak_FORECAST": vd["sidak_FORECAST"]["MEC-CRYEQ-UPSTATE"], "sidak_PROGRAM": vd["sidak_PROGRAM"]["MEC-CRYEQ-UPSTATE"],
            "p_id_max_p_shift_p_boot": vd["p"]["MEC-CRYEQ-UPSTATE"], "segment_verdicts": r["verdict"],
            "premise_power_T0.35_base0.05": {k: v["pass_calibrated"] for k, v in pd["power"].items() if k.startswith("T0.35_base0.05")}}
    P = r["primary"]
    pe = P["per_era"]
    note_is = (f"Pooled within-era Delta = D_up(corr >= 0.2) - D_up(corr < 0.2) on BTC up-stress days: {P['Delta']:+.3f} (90 % [{P['lb90']:+.3f}, {P['ub90']:+.3f}]; "
               f"q95 {P['null_q95']:.3f}; median {P['null_q50']:+.3f}; p_shift {P['p_shift']:.2f}): fails, not contradicted. E1 2018-20: high {pe['E1']['D_up_high']:+.3f} "
               f"({pe['E1']['up_high']} up / {pe['E1']['down_high']} down of {pe['E1']['n_high']}) vs low {pe['E1']['D_up_low']:+.3f} ({pe['E1']['up_low']} / "
               f"{pe['E1']['down_low']} of {pe['E1']['n_low']}), Delta {pe['E1']['Delta']:+.3f}; E3 2023-25H1: high {pe['E3']['D_up_high']:+.3f} ({pe['E3']['up_high']} / "
               f"{pe['E3']['down_high']} of {pe['E3']['n_high']}) vs low {pe['E3']['D_up_low']:+.3f} ({pe['E3']['up_low']} / {pe['E3']['down_low']} of "
               f"{pe['E3']['n_low']}), Delta {pe['E3']['Delta']:+.3f}. The 2018-20 absence is not explained by the state: in E3 the low state couples as much as the high. "
               "Arms (no weight): IWM passes (+0.232, lb90 0.017 > 0, above its q95 0.189), IVV +0.104 (fails q95 0.128), cuts 0.0 / 0.4 +0.010 / -0.002, 120-row "
               "window +0.052, the down side's state contrast -0.005.")
    H = r["holdout"]
    note_ho = (f"HO 2026-07-01 .. 12-21: 8 high-state and 2 low-state up-stress days; Delta {H['Delta']:+.3f} (high 0 up / 0 down of 8; low 1 up / 0 down of 2). "
               "The registered rule gives 'contradicts' (HO ub90 < 0), recorded as registered; the interval is degenerate ([-0.5, -0.5]: the two low-state days "
               "fall in one episode, so every bootstrap draw that has a low state repeats them) and the verdict rests on one QQQ tail day. The rule lacked a minimum "
               "low-state count for HO (a registration defect, disclosed as a mistake); read it as no information. The IS row does not support, so no clean_holdout "
               "support was possible.")
    rows = [C.record("MEC-CRYEQ-UPSTATE", "llm_in_sample", r["verdict"]["llm_in_sample"],
                     {**base, "pooled": {k: v for k, v in P.items()}, "arms": r["arms"]}, note=note_is, programme="CRYSTATE", data=DATA, registry=reg),
            C.record("MEC-CRYEQ-UPSTATE", "clean_holdout", r["verdict"]["clean_holdout"],
                     {**base, "HO": H, "degenerate_interval": True, "low_state_days": 2, "registration_defect": "no minimum low-state count for the HO row"},
                     note=note_ho, programme="CRYSTATE", data=DATA, registry=reg)]
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main()
