"""STOPBN record step (bookkeeping; the registered statistic is run.py's, frozen at the premise commit e92fcc1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stopbn.record

Three rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
D-STOPBN-P pooled (descriptive), MEC-STOPCAP-BN llm_in_sample / clean_holdout.
"""

from __future__ import annotations

from . import common as C

DATA = ("data/research/stopbn/res.json; data/research/stopbn/premise.json; data/research/stopbn/premise_a.json; data/research/stopbn/premise_b.json; "
        "data/research/stopbn/premise_c.json; research/reports/stopbn_2026-12-30.md")
COMMITS = {"premise_commit": "e92fcc1", "registered_commit": "3008baf", "ledger_commit": "d725d02"}
KEEP = ("cap", "n", "days", "q05", "q50", "q95", "p_gt4", "p_one_sided", "pass", "contra", "last_monday", "trades", "truth_q90_6sigma", "truth_n", "truth_gap",
        "winners_mae_q90_raw", "share_mae_lt", "loo_symbol_cap", "cap_max", "cap_min", "weeks", "weeks_stop_binds_below_4")


def _cell(c: dict) -> dict:
    return {k: c[k] for k in KEEP if k in c}


def main() -> list[dict]:
    pr, r = C.load("premise.json"), C.load("res.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **COMMITS}
    rows = [C.record("D-STOPBN-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]), "rb1": pr["rb1"],
        "bn_counts": pr["bn"]["eras"], "bn_symbols": pr["bn"]["symbols"], "bn_absent": pr["bn"]["absent"], "close_check": pr["bn"]["close_check"],
        "ps1d": {k: {e: (v[e] if e in v else None) for e in ("E1", "E2", "E3", "HO", "joint_IS_pass", "any_IS_contra")} if isinstance(v, dict) and "E1" in v else v
                 for k, v in pr["ps1d"].items()},
        "ip1": {"T_effect": pr["ip1"]["T_effect"], "joint_IS_power_T": pr["ip1"]["joint_IS_power_T"], "HO_power_T": pr["ip1"]["HO_power_T"],
                "later_read_needed": pr["ip1"]["later_read_needed"]},
        "amendments": ["feasibility check 'winners >= 50 every era' restated as '>= 100 each IS era' after the HO count (48) was seen"]},
        note="STOPBN premise outputs (commit e92fcc1; 10 / 10 checks). RB-1 exact on Bybit (4.9411991389389005 / 5.209386428219681). Binance: 20 of 23 perps, bn4h closes "
             "equal, stepper = trend_sleeves.walk; winners 155 / 114 / 171 / 48 on 90 / 79 / 99 / 24 days. PS-1(d): law A recovered (false support 0; boundary false "
             "contradiction 25 % across IS eras); the Bybit MAE shape with a true q90 of 4.0 gives about 5.4 under the 0.05 floor (support 0.99). IP-1 at 4.627: joint IS 0.33, HO 0.38 "
             "-> MEC-STOPCAP-BN-L.", data=DATA, registry=reg)]
    P, V = r["primary"], r["verdict"]
    n = {"FORECAST": r["n_FORECAST"], "PROGRAM": r["n_PROGRAM"]}
    f = lambda e: f"{P[e]['cap']:.2f} [{P[e]['q05']:.2f}, {P[e]['q95']:.2f}] ({P[e]['n']} winners on {P[e]['days']} days; 6-sigma truth {P[e]['truth_q90_6sigma']:.2f})"
    note = (f"Era-end H-STOP1 cap on Binance spec A (exit order, floor 0.05), entry-day bootstrap 90 %: E1 2021-22 {f('E1')} passes; E2 2023-24H1 {f('E2')} passes; "
            f"E3 2024H2-26H1 {f('E3')} misses by 0.05 (not contradicted); HO {f('HO')} passes but the IS row is inconclusive. The cap sits above 4.0 in every era "
            "(p(cap* > 4) 0.99 / 0.99 / 0.93 / 0.97) and above the 6-sigma truth in E1 / E2 / HO (gaps -0.30 / -0.57 / -0.84; E3 +0.09). Arms: cohort selector "
            "4.79 / 4.85 / 4.47 / 4.95 (same pattern); floor 0.25: 4.11 / 4.18 / 3.69 / 4.21 (E3 contradicts; under the truth by 0.13-0.84 in IS); floor 0.5: 3.60 / 3.72 / "
            "3.10 / 3.66 (E1 / E3 contradict). Bybit comparator 4.94 / 5.21. The premise's null says a support would read as structural to the floor, not as wider excursions.")
    for seg, extra in (("llm_in_sample", {"eras": {e: _cell(P[e]) for e in C.IS_ERAS}}), ("clean_holdout", {"HO": _cell(P["HO"])})):
        rows.append(C.record("MEC-STOPCAP-BN", seg, V[seg], {
            **base, "kind": "mechanical", "prior": C.PRIOR["MEC-STOPCAP-BN"], "family": "DESKAUD", "ledger_family": r["ledger_family"], "n_trials": n,
            "holm": r["holm"], "sidak_FORECAST": r["sidak_FORECAST"], "sidak_PROGRAM": r["sidak_PROGRAM"], "p_id_largest_IS": r["p_id_largest_IS"],
            "segment_verdicts": {"llm_in_sample": V["llm_in_sample"], "clean_holdout": V["clean_holdout"]}, "era_pass": V["eras"],
            "same_path_as_killmon": r["same_path_as_killmon"], "premise_power_T4.627": {"joint_IS": pr["ip1"]["joint_IS_power_T"], "HO": pr["ip1"]["HO_power_T"]},
            "arms": {a: {e: _cell(c) for e, c in cells.items()} for a, cells in r["arms"].items()}, "arm_verdicts": {a: {k: v[k] for k in ("llm_in_sample", "clean_holdout")}
                                                                                                                for a, v in r["arm_verdicts"].items()},
            "bybit_comparator": r["bybit_comparator"], "later_read": "MEC-STOPCAP-BN-L (ledger blocked: needs a user-approved bn1h refresh)", **extra},
            note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main()
