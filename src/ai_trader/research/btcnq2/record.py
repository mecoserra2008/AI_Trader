"""BTCNQ2 result rows (block rules as registered, 5d56ee9).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.btcnq2.record <registration commit> <premise commit>

D-BTCNQ2-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-BTCNQ-TAILBETA and
OSA-NQVAR-TAG: llm_in_sample and clean_holdout rows with Holm within BTCNQ2 and Sidak at ledger n_trials(FORECAST) and PROGRAM
as harsh readings. MEC-BTCNQ-TAILBETA-L writes nothing today (btcnq2.later after 2028-01-10).
"""

from __future__ import annotations

import sys

from . import common as C


def main(reg: str, prem: str) -> None:
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    R = C.load("res.json")
    a, c, d = P["a"], P["c"], P["d"]
    C.record("D-BTCNQ2-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": C.FAMILY,
              "all_pass": pr["all_pass"], "checks": pr["checks"], "align": a["align"], "roll_evidence": a["roll_evidence"], "qa": a["qa"],
              "counts_qa": a["counts_qa"], "counts_raw": a["counts_raw"], "h1": a["h1"], "rb1": {k: v for k, v in P["b"].items() if k != "checks"},
              "lines": c["lines"], "lines_shift_only": c["lines_shift_only"], "max_size_registered": c["max_size_registered"],
              "max_size_shift_only": c["max_size_shift_only"], "max_size_normal": c["max_size_normal"], "forbes_rigobon": c["forbes_rigobon"],
              "power_tailbeta": c["power"], "tag_premise": d["segments"], "pins": pr["pins"]},
             note=("BTCNQ2 premise outputs: BTC_F / NQ_F same CME dates; roll gaps found (NQ_F - NDX sd 1.42 / 1.70 % on expiry / next rows vs "
                   "0.17 %; BTC_F next row +0.51 %) -> roll QA (12.8 % of pairs); tail days 44 / 26 / 11 / 39 (IS 120), HO 9; RB-1 BTCEQ b_cash "
                   "0.537933, CORR-L 2024 0.330473, CRYEQ E3 0.40625 / 0.09375 equal; shift-only lines size up to 0.10 -> most conservative lines "
                   "over four real-path families (IS 1.687 / -1.859, sizes <= 0.050); Forbes-Rigobon: constant beta 0.3 gives tail corr 0.42 vs "
                   "0.15 with slope contrast +0.004; tag shift null median +0.18 -> paired sign-flip test (size 0.047) (descriptive placeholder verdict)"),
             data="data/research/btcnq2/premise.json", registry=registry)
    mu = R["multiplicity"]
    nt = mu["n_trials"]
    hid = "MEC-BTCNQ-TAILBETA"
    T = R[hid]
    V, I, H = T["verdict"], T["segments"]["IS"], T["segments"]["HO"]
    common = {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY, "prior": C.PRIOR[hid], "lines": T["lines"]}
    per = {p: T["segments"][p] for p in C.PERIODS}
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common | {"segment": I, "periods": per, "period_ok": T["period_ok"], "decisive_p": T["p_cal_IS"], "holm_programme": mu["holm"][hid],
                       "sidak": {"family": mu["sidak_family"][hid], "program": mu["sidak_program"][hid]}, "arms": T["arms"], "power_premise": c["power"]},
             note=(f"BTCNQ2 {hid} llm_in_sample: {V['llm_in_sample']}; BTC_F daily z on NQ_F z after the roll QA, 2018-03 .. 2026-06: beta_tail "
                   f"{I['b_tail']:.3f} ({I['n_tail']} days with |z_N| > 2) vs beta_body {I['b_body']:.3f} ({I['n_body']}), diff {I['diff']:+.3f}, "
                   f"t {I['t']:.2f} (lines {T['lines']['IS']['pass']:.3f} / {T['lines']['IS']['contra']:.3f}); periods "
                   + ", ".join(f"{C.PERIOD_NAMES[p]} {per[p]['diff']:+.3f} (t {per[p]['t']:.2f}, {per[p]['n_tail']})" for p in C.PERIODS)
                   + f"; tail correlation {I['corr_tail']:.2f} vs body {I['corr_body']:.2f} (Forbes-Rigobon: correlation rises, slope does not); "
                   f"ES arm diff {T['arms']['ES_F']['IS']['diff']:+.3f}; calibrated p {T['p_cal_IS']:.3f}; Sidak FORECAST / PROGRAM 1.0."),
             data="data/research/btcnq2/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common | {"segment": H, "ho_alone": T["ho_alone"], "power_premise": {k: v["HO_pass"] for k, v in c["power"].items()}, "later_read": f"{hid}-L"},
             note=(f"BTCNQ2 {hid} clean_holdout: {V['clean_holdout']}; 2026-07-01 .. 12-21: beta_tail {H['b_tail']:.3f} ({H['n_tail']} tail days) vs "
                   f"beta_body {H['b_body']:.3f}, diff {H['diff']:+.3f}, t {H['t']:.2f} (lines {T['lines']['HO']['pass']:.3f} / {T['lines']['HO']['contra']:.3f}); "
                   f"premise HO power 0.09-0.11 at 0.20 (IP-1: {hid}-L reads calendar 2027)."),
             data="data/research/btcnq2/res.json", registry=registry)
    hid = "OSA-NQVAR-TAG"
    G = R[hid]
    V, I, H = G["verdict"], G["segments"]["IS"], G["segments"]["HO"]
    common = {"registered": reg, "premise_commit": prem, "ledger_family": "FORECAST", "n_trials": nt, "family": C.FAMILY, "prior": C.PRIOR[hid]}
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common | {"segment": I, "decisive_p": I["p_up"], "holm_programme": mu["holm"][hid],
                       "sidak": {"family": mu["sidak_family"][hid], "program": mu["sidak_program"][hid]}, "power_premise": d["segments"]["IS"]["power_paired"]},
             note=(f"BTCNQ2 {hid} llm_in_sample: {V['llm_in_sample']}; {I['n_joint']} joint BTC-NQ 1h moves (|z| > 2 same sign) 2024-11-26 .. 2026-06-30: "
                   f"recall NQ-variance tag {I['recall_B']:.3f} vs cash tag {I['recall_A']:.3f} at rates {I['rate_B']:.3f} / {I['rate_A']:.3f} "
                   f"(B only {I['n_B_only']}, A only {I['n_A_only']}, both {I['n_both']}), paired sign-flip p {I['p_up']:.4f}; Holm {mu['holm'][hid]:.3f}; "
                   f"arms: not beyond NQ variance forecasting (diff {I['diff']:.3f} < shift-null q95 {I['arm_shift_null']['q95']:.3f}); among NQ big hours "
                   f"the joint share is {I['arm_nq_big_hours']['joint_share_of_big_in_A']:.2f} in A vs {I['arm_nq_big_hours']['joint_share_of_big_in_B']:.2f} in B "
                   f"(B wins by catching more NQ big hours, not by a stronger BTC response); Sidak FORECAST {mu['sidak_family'][hid]:.3f}."),
             data="data/research/btcnq2/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common | {"segment": H, "power_premise": d["segments"]["HO"]["power_paired"]},
             note=(f"BTCNQ2 {hid} clean_holdout: {V['clean_holdout']}; {H['n_joint']} joint moves 2026-07-01 .. 12-22: recall B {H['recall_B']:.3f} vs "
                   f"A {H['recall_A']:.3f} (B only {H['n_B_only']}, A only {H['n_A_only']}), paired p {H['p_up']:.4f}; shift-null q95 "
                   f"{H['arm_shift_null']['q95']:.3f} not exceeded; premise HO power 0.73 at b0 0.5."),
             data="data/research/btcnq2/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
