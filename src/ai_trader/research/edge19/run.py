"""EDGE19 run (frozen at the premise commit; refuses without the premise's all_pass, RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge19.run

OVL-VENUE-SWITCH: venue.build on FUTCARRY's registered panel; per segment the net saving S = 365 x sum(saving - costs) / sum(days)
against always-perp, month-cluster bootstrap (10,000) and CR1 t(G - 1) 90 % intervals (common.v_cell); rule common.v_verdicts.
Arms (no verdict weight): CME leg 6 bp; thresholds 5 / 15 %/yr; always-CME (FUTCARRY's -C); the rule's S against the premise's
timing null q95 per era.
OVL-STOP44-WS16: spec A walked at stop_k_ 4.0 and 4.4 (stop.walk_arm, identical entries); per era D = mean net R (4.4) - mean net R
(4.0), block label-swap randomisation test with the premise's block length (30 days; 10,000 swaps; common.flip_test); rule
common.s_verdicts on the flip cells. Companions: the percentile block bootstrap at the same blocks (premise: over-rejects at 1 and
10 days), the flip test at 10 days, stop-out shares, k 4.2 and 5.0 arms.
Multiplicity: Holm over the two ids on each id's decisive p (the larger IS-era one-sided p); Sidak at origin's ledger N (CARRY /
TREND_OVERLAY and PROGRAM).
"""

from __future__ import annotations

import numpy as np

from . import common as C


def venue(pr: dict) -> dict:
    from . import venue as V

    I = V.inputs()
    b = V.build(I)
    cells = V.cells(b)
    vd = C.v_verdicts(cells)
    arms = {"cme_leg_6bp": V.cells(V.build(I, cme_bp=C.CME_LEG_BP_ARM), seed_off=100, B=2000),
            "thr_5pct": V.cells(V.build(I, thr=0.05), seed_off=200, B=2000),
            "thr_15pct": V.cells(V.build(I, thr=0.15), seed_off=300, B=2000),
            "always_cme": V.cells(V.restate(b, np.ones_like(b["state"])), seed_off=400, B=2000)}
    arm_v = {k: C.v_verdicts(v) for k, v in arms.items()}
    pv = C.load("premise_v.json")
    q95 = pv["null"]["timing_real"]["S_q95"]
    timing = {s: {"S": cells[s].get("S"), "timing_q95": q95[s], "beats": (cells[s].get("S") is not None and cells[s]["S"] > q95[s])} for s in C.V_SEGS}
    p_id = max(cells[e].get("p_boot") or 1.0 for e in ("E1", "E2"))
    cnt = V.counts(b)
    return {"cells": cells, "verdict": vd, "arms": arms, "arm_verdicts": arm_v, "timing_vs_null": timing, "counts": cnt, "p_id": p_id}


def stop(pr: dict) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    from . import stop as S

    L = int(pr["registered"]["stop_block_days"])
    st = S.stream()
    assert st["symbols"] == C.load("premise_s.json")["symbols"]
    costs = TS._costs()
    assert costs == C.load("premise_s.json")["costs"], "config costs changed since the premise"
    a0 = S.walk_arm(st, C.S_K0, costs)
    a1 = S.walk_arm(st, C.S_K1, costs)
    cells, boot, flip10, share = {}, {}, {}, {}
    for k, e in enumerate(C.S_SEGS):
        M = S.seg_matrix(a0, a1, e, L)
        cells[e] = {**C.flip_test(M, np.random.default_rng(C.SEED + 1000 + k)), "blocks": int(M.shape[0]), "n0": int(M[:, 1].sum()), "n1": int(M[:, 3].sum()),
                    "meanR0": float(M[:, 0].sum() / M[:, 1].sum()), "meanR1": float(M[:, 2].sum() / M[:, 3].sum())}
        boot[e] = C.s_cell(M, C.SEED + 1100 + k)
        flip10[e] = C.flip_test(S.seg_matrix(a0, a1, e, 10), np.random.default_rng(C.SEED + 1200 + k))
        from ai_trader.research.stopbn import common as SC

        lo, hi = SC.ERAS[e]
        sh = {}
        for name, a in (("k4.0", a0), ("k4.4", a1)):
            m = (a["entry_ms"] >= lo) & (a["entry_ms"] < hi)
            sh[name] = {"stop_share": float((a["why"][m] == "stop").mean()), "mean_R_stops": float(a["R"][m][a["why"][m] == "stop"].mean()),
                        "mean_R_signal": float(a["R"][m][a["why"][m] == "signal"].mean()), "median_R": float(np.median(a["R"][m]))}
        share[e] = sh
        C.log(f"[stop] {e}: D {cells[e]['D']:+.4f} p_hi {cells[e]['p_hi']:.4f} p_lo {cells[e]['p_lo']:.4f} pass {cells[e]['pass']} contra {cells[e]['contra']}")
    vd = C.s_verdicts(cells)
    arms_k = {}
    for kk in (4.2, 5.0):
        ak = S.walk_arm(st, kk, costs)
        arms_k[str(kk)] = {}
        for k, e in enumerate(C.S_SEGS):
            M = S.seg_matrix(a0, ak, e, L)
            arms_k[str(kk)][e] = C.flip_test(M, np.random.default_rng(C.SEED + 1300 + 10 * int(kk * 10) + k))
    p_id = max(cells[e]["p_hi"] for e in C.S_IS)
    return {"block_days": L, "cells": cells, "verdict": vd, "boot_companion": boot, "boot_verdict": C.s_verdicts(boot), "flip_10d": flip10,
            "flip_10d_verdict": C.s_verdicts(flip10), "exit_mix": share, "arms_k": arms_k, "arms_k_verdicts": {k: C.s_verdicts(v) for k, v in arms_k.items()},
            "p_id": p_id}


def main() -> dict:
    pr = C.gate()
    v = venue(pr)
    C.log("[venue]", v["verdict"], {s: (v["cells"][s].get("S"), v["cells"][s].get("lb90"), v["cells"][s].get("lb90_t")) for s in C.V_SEGS})
    s = stop(pr)
    C.log("[stop]", s["verdict"])
    h = C.holm({"OVL-VENUE-SWITCH": v["p_id"], "OVL-STOP44-WS16": s["p_id"]})
    n = {"CARRY": C.n_trials("CARRY"), "TREND_OVERLAY": C.n_trials("TREND_OVERLAY"), "PROGRAM": C.n_trials("PROGRAM")}
    fam = {"carry": C.ledger_family("carry"), "TRISK": C.ledger_family("TRISK")}
    mult = {"holm": h, "n_trials": n, "ledger_family": fam,
            "sidak": {"OVL-VENUE-SWITCH": {"CARRY": C.sidak(v["p_id"], n["CARRY"]), "PROGRAM": C.sidak(v["p_id"], n["PROGRAM"])},
                      "OVL-STOP44-WS16": {"TREND_OVERLAY": C.sidak(s["p_id"], n["TREND_OVERLAY"]), "PROGRAM": C.sidak(s["p_id"], n["PROGRAM"])}}}
    tier3a = {"OVL-VENUE-SWITCH": bool(v["verdict"]["llm_in_sample"] == "supports" and v["verdict"]["clean_holdout"] == "supports"),
              "OVL-STOP44-WS16": bool(s["verdict"]["llm_in_sample"] == "supports" and s["verdict"]["clean_holdout"] == "supports")}
    res = {"venue": v, "stop": s, "multiplicity": mult, "tier3a": tier3a, "premise_all_pass": pr["all_pass"]}
    C.save("res.json", res)
    C.log("[run] holm", h, "tier3a", tier3a)
    return res


if __name__ == "__main__":
    main()
