"""CRYUP record step (bookkeeping; the registered statistic is run.py's, frozen at the premise commit 4ff4729).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.cryup.record [posthoc | record]

posthoc  Labelled post hoc descriptives (no verdict weight), data/research/cryup/post_hoc.json: leave-one-episode-out ranges of D_up
         per era; E1 split by year (2018 / 2019 / 2020); the up-stress days' QQQ z list per era is NOT stored (counts only).
record   Three rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
         D-CRYUP-P pooled (descriptive), MEC-CRYEQ-UP llm_in_sample / clean_holdout.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D

DATA = ("data/research/cryup/res_up.json; data/research/cryup/verdicts.json; data/research/cryup/premise.json; data/research/cryup/post_hoc.json; "
        "research/reports/cryup_2026-12-30.md")
COMMITS = {"premise_commit": "4ff4729", "registered_commit": "e6c4b1b", "ledger_commit": "f6aba36"}


def loo_episode(p: pl.DataFrame, era: str) -> dict:
    x = p.filter((pl.col("era") == era) & pl.col("ustress"))
    ep = C.episodes(x["ds"].to_list())
    a, b = x["up"].to_numpy(), x["down"].to_numpy()
    vals = [float((a[ep != k].sum() - b[ep != k].sum()) / max((ep != k).sum(), 1)) for k in np.unique(ep)]
    return {"min": float(min(vals)), "max": float(max(vals)), "episodes": len(vals)}


def posthoc() -> dict:
    out: dict = {"label": "post hoc, labelled, no verdict weight"}
    p = D.pairs("QQQ", C.K_UP)
    out["loo_episode_D_up"] = {e: loo_episode(p, e) for e in C.SEGS}
    yr = {}
    for y in ("2018", "2019", "2020"):
        x = p.filter(pl.col("ds").str.starts_with(y) & pl.col("ustress"))
        yr[y] = {"n": x.height, "up": int(x["up"].sum()), "down": int(x["down"].sum()),
                 "D_up": float((x["up"].sum() - x["down"].sum()) / x.height) if x.height else None}
    out["E1_by_year"] = yr
    C.save("post_hoc.json", out)
    C.log("posthoc", out)
    return out


def _cell(v: dict) -> dict:
    keep = ("n_days", "n_stress", "episodes", "up", "down", "D_up", "lb90", "ub90", "lb90_day", "ub90_day", "null_q05", "null_q50", "null_q95", "null_n", "p_shift",
            "null_parent_q50", "null_parent_q95", "p_boot", "D_up_ordinary", "D_up_downstress", "pass_day_rule", "pass", "contra")
    return {k: v[k] for k in keep if k in v}


def main() -> list[dict]:
    pr = C.load("premise.json")
    r, vd, ph = C.load("res_up.json"), C.load("verdicts.json"), C.load("post_hoc.json")
    pc, pa = C.load("premise_c.json"), C.load("premise_a.json")
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": C.PROGRAMME, **COMMITS}
    rows = []
    rows.append(C.record("D-CRYUP-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "thresholds_q95": pr["thresholds_q95"], "rb1": {"pilot_up_1.5": [53, 33, 60, 10], "pilot_up_2.0": [27, 16, 31, 8], "pilot_down_1.5": [45, 45, 32, 11],
                                                         "cryeq_down_side_exact": True, "cryeq_thresholds_exact": True},
        "counts_up_stress": {e: pa["pairs"]["QQQ_1.5"][e] for e in C.SEGS},
        "null_real": {e: {k: pc["real"][e][k] for k in ("null_q50", "null_q95", "parent_null_q95", "false_pass_day_rule", "false_pass_calibrated")} for e in C.SEGS},
        "synthetic": pc["synthetic"], "power_T0.4": {e: {d: pc["power"][e][f"T0.4_D{d}"]["pass"] for d in (0.15, 0.2, 0.3)} for e in C.SEGS},
        "power_joint_IS_T0.4": {d: pc["power"]["joint_IS"][f"T0.4_D{d}"] for d in (0.15, 0.2, 0.3)},
        "amendments": ["calibrated rule with the ordinary-day shift null replaces the ideation's day bootstrap", "ETH arm on lake Binance ETHUSDT 1h"],
        "disclosed": "first run's 1-in-5 pseudo-set subsample (300 synthetic worlds) failed two checks by sampling noise; rerun on every set, thresholds unchanged"},
        note="CRYUP premise outputs (commit 4ff4729; 9 / 9 checks). RB-1 exact (pilot up / down counts; MEC-CRYEQ-STRESS's down side from CRYEQ's frozen code). "
             "The ordinary-day null is centred above zero (+0.02 to +0.06), so the ideation's day-bootstrap rule (false pass 6.5-11.9 %) was replaced by the calibrated rule before registration.",
        data=DATA, registry=reg))
    n = {"FORECAST": vd["n_FORECAST"], "PROGRAM": vd["n_PROGRAM"]}
    P = r["primary"]
    f = lambda e: (f"{P[e]['D_up']:.3f} ({P[e]['up']} up / {P[e]['down']} down of {P[e]['n_stress']}; lb90 {P[e]['lb90']:.3f}; threshold {P[e]['null_q95']:.3f}; "
                   f"{'passes' if P[e]['pass'] else 'fails'})")
    note = (f"QQQ's up-minus-down tail asymmetry on BTC up-stress days (BTC-USD UTC day > +1.5 trailing sd), calibrated rule: E1 2018-20 D_up {f('E1')}, E2 2021-22 {f('E2')}, "
            f"E3 2023-25H1 {f('E3')}; GAP {f('GAP')}; HO {f('HO')}. E1 is not contradicted (ub90 {P['E1']['ub90']:.3f}). Down side on down-stress days (CRYEQ, recomputed): "
            "0.178 / 0.533 / 0.406 / GAP 0.455 / HO 0.545: the up-side coupling is about half the down side's in every era and absent in 2018-20. Pooled IS D_up 0.178 "
            "(37 up / 11 down of 146, passes its own null, descriptive). Arms: IVV and IWM pass E2 / E3 and miss E1 (0.113 / 0.132 vs 0.159 / 0.134); ETH as the crypto leg "
            "passes E1-E3 (0.145 / 0.229 / 0.320); +2 sd passes E3 only; 16:00 ET alignment passes E2 / E3 (E1 only 12 days); union passes E2 only; the ideation's day-bootstrap "
            "rule gives the same IS pattern (E1 fails).")
    for seg, v, extra in (("llm_in_sample", r["verdict"]["llm_in_sample"], {"eras": {e: _cell(P[e]) for e in C.IS_ERAS}, "reported_GAP": _cell(P["GAP"])}),
                          ("clean_holdout", r["verdict"]["clean_holdout"], {"HO": _cell(P["HO"])})):
        rows.append(C.record("MEC-CRYEQ-UP", seg, v, {
            **base, "kind": "mechanical", "prior": C.PRIOR["MEC-CRYEQ-UP"], "family": "DESKAUD", "ledger_family": "FORECAST", "n_trials": n,
            "holm": vd["holm"]["MEC-CRYEQ-UP"], "sidak_FORECAST": vd["sidak_FORECAST"]["MEC-CRYEQ-UP"], "sidak_PROGRAM": vd["sidak_PROGRAM"]["MEC-CRYEQ-UP"],
            "p_id_largest_IS_p_shift": vd["p"]["MEC-CRYEQ-UP"], "segment_verdicts": r["verdict"], "thresholds_match": r["thresholds_match"],
            "premise_power_T0.4_D0.15": {e: pc["power"][e]["T0.4_D0.15"]["pass"] for e in ("E1", "E2", "E3", "HO")},
            "arms": {a: {e: _cell(c) for e, c in cells.items()} for a, cells in r["arms"].items()}, "asymmetry_table": r["asymmetry_table"],
            "fr_companion": r["fr_companion"], "pooled_IS_descriptive": _cell(r["pooled_IS_descriptive"]), "day_rule_verdicts": r["day_rule_verdicts"],
            "loo_episode_D_up_post_hoc": ph["loo_episode_D_up"], "E1_by_year_post_hoc": ph["E1_by_year"], **extra}, note=note, data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    for st in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": main}[st]()
