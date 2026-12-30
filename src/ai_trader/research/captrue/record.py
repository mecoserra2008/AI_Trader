"""CAPTRUE record step (bookkeeping; the registered statistics are run.py's, frozen at the premise commit 5da0f34 apart from the
syntax fix disclosed in the report).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.captrue.record

Five rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured): D-CAPTRUE-P
pooled (descriptive), MEC-STOPTRUTH-BYNEW and OSA-STOPCAP-SHADOW llm_in_sample / clean_holdout.
"""

from __future__ import annotations

from . import common as C

DATA = ("data/research/captrue/res.json; data/research/captrue/res_truth.json; data/research/captrue/res_shadow.json; data/research/captrue/premise.json; "
        "data/research/captrue/premise_a.json; data/research/captrue/premise_a2.json; data/research/captrue/premise_b.json; data/research/captrue/premise_c.json; "
        "research/reports/captrue_2026-12-30.md")
COMMITS = {"premise_commit": "5da0f34", "registered_commit": "bfa28ba", "ledger_commit": "801d833"}
TKEEP = ("q90", "n", "days", "q05", "q50", "q95", "pass", "contra", "units", "p_outside", "share_gt4", "share_gt5", "arm_truth5", "arm_young", "age_terciles",
         "age_unknown_n", "arm_symbol_boot")
SKEEP = ("T", "weeks", "err_shadow", "err_coded", "err_pinned4", "d1", "d2", "d1_q05", "d1_q95", "d2_q05", "d2_q95", "p_d1", "p_d2", "pass", "contra",
         "shadow_end", "shadow_mean", "shadow_min", "shadow_max", "n_shadow_end")


def _t(c: dict) -> dict:
    return {k: c[k] for k in TKEEP if k in c}


def _s(c: dict) -> dict:
    return {**{k: c["primary"][k] for k in SKEEP if k in c["primary"]}, "T_n": c["T_n"], "coded_end": c["coded_end"], "coded_mean": c["coded_mean"],
            "arms": {a: {k: c[a][k] for k in ("err_shadow", "d1", "d2", "d1_q95", "d2_q95", "pass", "contra")} for a in c if a.startswith("arm_n0_")}}


def main(notes: dict) -> list[dict]:
    pr, r, t, s = C.load("premise.json"), C.load("res.json"), C.load("res_truth.json"), C.load("res_shadow.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **COMMITS, "early_run": "2026-12-30 (ideation: after 2027-01-01 02:00), desk request, disclosed",
            "code_fix_after_registration": "run.py age-tercile dict comprehension had a syntax error at 5da0f34 (never imported by the premise); rewritten with the same "
                                           "bins before any run produced output (descriptive arm only; no statistic changed)"}
    n = {"FORECAST": r["n_FORECAST"], "PROGRAM": r["n_PROGRAM"]}
    rows = [C.record("D-CAPTRUE-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]), "rb1": pr["rb1"],
        "by_counts": pr["by"]["counts"], "by_counts_overlap": pr["by"]["counts_overlap"], "close_check": pr["by"]["close_check"], "shadow_design": pr["shadow_design"],
        "ip1": pr["ip1"], "convergence": pr["ps1d"]["convergence"], "floor_drift": pr["ps1d"]["floor_drift_lawB_q90_4"],
        "amendments": ["shadow verdict: every IS segment (power 0.00) -> equal-weight IS pool with a no-contradiction clause (power 0.05-0.06)",
                       "HO continues the last IS replay, marked from 2026-07-01", "per-segment false-support check (100 worlds, 0.11) -> pooled check (200 worlds)",
                       "truth universe = every warm new coin (ideation's 534 = new coins with >= 2,000 1h bars)"]},
        note=notes["premise"], data=DATA, registry=reg)]
    for seg in ("llm_in_sample", "clean_holdout"):
        key = "IS" if seg == "llm_in_sample" else "HO"
        rows.append(C.record("MEC-STOPTRUTH-BYNEW", seg, t["verdict"][seg], {
            **base, "kind": "mechanical", "prior": C.PRIOR["MEC-STOPTRUTH-BYNEW"], "family": "DESKAUD", "ledger_family": r["ledger_family"], "n_trials": n,
            "holm": r["holm"]["MEC-STOPTRUTH-BYNEW"], "sidak_FORECAST": r["sidak_FORECAST"]["MEC-STOPTRUTH-BYNEW"], "sidak_PROGRAM": r["sidak_PROGRAM"]["MEC-STOPTRUTH-BYNEW"],
            "p_IS": r["p_IS"]["MEC-STOPTRUTH-BYNEW"], "segment_verdicts": t["verdict"], "band": list(C.BAND), "cell": _t(t["cells"][key]),
            "overlap_control": _t(t["overlap_control"][key]), "premise_power_q4.3": {"IS": "0.77-1.00", "HO": "0.05-0.67"},
            "later_read": "MEC-STOPTRUTH-BYNEW-L (ledger blocked: needs a user-approved by1h refresh)"},
            note=notes["truth"], data=DATA, registry=reg))
    for seg in ("llm_in_sample", "clean_holdout"):
        keys = C.SH_IS if seg == "llm_in_sample" else C.SH_HO
        rows.append(C.record("OSA-STOPCAP-SHADOW", seg, s["verdict"][seg], {
            **base, "kind": "own structural vs alternative", "prior": C.PRIOR["OSA-STOPCAP-SHADOW"], "family": "DESKAUD", "ledger_family": r["ledger_family"], "n_trials": n,
            "holm": r["holm"]["OSA-STOPCAP-SHADOW"], "sidak_FORECAST": r["sidak_FORECAST"]["OSA-STOPCAP-SHADOW"], "sidak_PROGRAM": r["sidak_PROGRAM"]["OSA-STOPCAP-SHADOW"],
            "p_IS": r["p_IS"]["OSA-STOPCAP-SHADOW"], "segment_verdicts": {k: v for k, v in s["verdict"].items()}, "arm_verdicts": s["arm_verdicts"],
            "pool": s["pools"]["primary"]["IS" if seg == "llm_in_sample" else "HO"], "pools_arms": {a: s["pools"][a] for a in s["pools"] if a != "primary"},
            "segments": {k: _s(s["cells"][k]) for k in keys}, "premise_power": {"IS_pool": "0.05-0.06", "every_segment": 0.0, "HO_joint": "0.00-0.002"},
            "later_read": "OSA-STOPCAP-SHADOW-L (ledger running_passive, lake)"},
            note=notes["shadow"], data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    import json
    import sys

    main(json.loads(open(sys.argv[1], encoding="utf-8").read()))
