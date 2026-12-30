"""D2FINE test (block D2FINE in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
premise.json exists with every check passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name d2fine --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.d2fine.run

MEC-D2FOMC-5M: pooled IS RR_A (+60 .. +90) and RR_B (+90 .. +120) of the 5m RV against the same-month placebo references
(A at 1.2, B at 1.5; 2,000 draws, seed SEED + 500), the holdout against its own 2,000 draws (seed SEED + 600); companions
(meeting-cluster bootstrap B 10,000, seed SEED + 1; QMLE z); arms (no verdict weight) -> res.json.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as DA
from . import premise as PR
from . import stats as ST


def _arm(P, D, an, w, k="RV", cap=True, seed=0) -> dict:
    X = DA.col(P, w, k)
    med = ST.med_for(X, P["days"], D["S"]["fomc"])
    pm = ST.totals(X, P["pos"], an, med, cap=cap)
    out = {"pooled_IS": ST.rr_sel(pm, C.IS_ERAS, 2)}
    for e in C.SEGS:
        out[e] = ST.rr_sel(pm, (e,), 1)
    sel = np.array([e in C.IS_ERAS for e in pm["era"]], bool)
    b = ST.boot(pm, pm, sel, 2000, seed)
    out["IS_band90"] = [b.get("lb90_a"), b.get("ub90_a")]
    out["per_meeting"] = [{"ds": a[1], "era": e, "ratio": float(n / d) if d > 0 else None} for a, e, n, d in zip(an, pm["era"], pm["N"], pm["D"], strict=True) if d > 0]
    return out


def main() -> dict:
    C.gate()
    P = DA.panel()
    D = PR.design(P)
    XA, XB = DA.col(P, "A"), DA.col(P, "B")
    mA, mB = D["med"]["A"], D["med"]["B"]
    an = D["an_is"] + D["an_ho"]
    pmA, pmB = ST.totals(XA, P["pos"], an, mA), ST.totals(XB, P["pos"], an, mB)
    both = (pmA["D"] > 0) & (pmB["D"] > 0)
    for pm in (pmA, pmB):
        pm["D"] = np.where(both, pm["D"], 0.0)
        pm["N"] = np.where(both, pm["N"], 0.0)
    rr_a, rr_b = ST.rr_sel(pmA, C.IS_ERAS, C.MIN_REL_IS), ST.rr_sel(pmB, C.IS_ERAS, C.MIN_REL_IS)
    sim = ST.placebo(XA, XB, P["pos"], D["an_is"], D["pool"], D["evd"], mA, mB, (C.A_H0,), (C.B_H,), C.N_REF, C.SEED + 500, C.MIN_REL_IS,
                     eras=C.IS_ERAS)
    dec = ST.decide(rr_a, rr_b, sim["A"][C.A_H0], sim["B"][C.B_H])
    is_sel = np.array([e in C.IS_ERAS for e in pmA["era"]], bool)
    bt = ST.boot(pmA, pmB, is_sel, C.N_BOOT, C.SEED + 1)
    qa = ST.qmle(pmA["N"][is_sel], pmA["D"][is_sel], C.A_H0)
    qb = ST.qmle(pmB["N"][is_sel], pmB["D"][is_sel], C.B_H)
    eras = {}
    for e in C.IS_ERAS:
        ra, rb = ST.rr_sel(pmA, (e,), 1), ST.rr_sel(pmB, (e,), 1)
        es = np.array([x == e for x in pmA["era"]], bool)
        eras[e] = {"rr_a": ra, "rr_b": rb, "meetings": int((es & both).sum()),
                   "p_a_at_1.2": ST.p_high(ra, sim["eraA"][e]), "q_b_low_at_1.5": ST.p_low(rb, sim["eraB"][e]),
                   "p_b_high_at_1.5": ST.p_high(rb, sim["eraB"][e]), "boot": ST.boot(pmA, pmB, es, 2000, C.SEED + 10 + len(eras))}
    is_v = dec["verdict"]
    C.log("IS", rr_a, rr_b, {k: dec[k] for k in ("p_a_at_1.2", "q_b_low_at_1.5", "p_b_high_at_1.5", "verdict")})
    # holdout
    ho_sel = np.array([e == "HO" for e in pmA["era"]], bool)
    rr_a_ho, rr_b_ho = ST.rr_sel(pmA, ("HO",), C.MIN_REL_HO), ST.rr_sel(pmB, ("HO",), C.MIN_REL_HO)
    sh = ST.placebo(XA, XB, P["pos"], D["an_ho"], D["pool"], D["evd"], mA, mB, (C.A_H0,), (C.B_H,), C.N_REF, C.SEED + 600, C.MIN_REL_HO)
    dho = ST.decide(rr_a_ho, rr_b_ho, sh["A"][C.A_H0], sh["B"][C.B_H])
    ho_v = "supports" if (is_v == "supports" and dho["pass"]) else ("contradicts" if dho["fail"] else "inconclusive")
    ov = "supports" if is_v == ho_v == "supports" else ("contradicts" if "contradicts" in (is_v, ho_v) else "inconclusive")
    C.log("HO", rr_a_ho, rr_b_ho, dho["verdict"], is_v, ho_v, ov)
    # arms (no verdict weight)
    arms = {"PL_120_180": _arm(P, D, an, "PL", seed=C.SEED + 40), "PC_30_60": _arm(P, D, an, "PC", seed=C.SEED + 41),
            "A_uncapped": _arm(P, D, an, "A", cap=False, seed=C.SEED + 42), "B_uncapped": _arm(P, D, an, "B", cap=False, seed=C.SEED + 43),
            "A_squared_window_return": _arm(P, D, an, "A", "R2", seed=C.SEED + 44), "B_squared_window_return": _arm(P, D, an, "B", "R2", seed=C.SEED + 45),
            "H15_squared_hour_return": _arm(P, D, an, "H15", "R2", seed=C.SEED + 46)}
    per = [{"ds": a[1], "era": e, "ratio_a": float(na / da) if da > 0 else None, "ratio_b": float(nb / db) if db > 0 else None}
           for a, e, na, da, nb, db in zip(an, pmA["era"], pmA["N"], pmA["D"], pmB["N"], pmB["D"], strict=True) if da > 0]
    arms["per_meeting_AB"] = per
    ks = [i for i, e in enumerate(pmA["era"]) if e in C.IS_ERAS and both[i]]
    loo_a = [float(pmA["N"][[j for j in ks if j != i]].sum() / pmA["D"][[j for j in ks if j != i]].sum()) for i in ks]
    loo_b = [float(pmB["N"][[j for j in ks if j != i]].sum() / pmB["D"][[j for j in ks if j != i]].sum()) for i in ks]
    arms["leave_one_meeting_out_IS"] = {"A": [min(loo_a), max(loo_a)], "B": [min(loo_b), max(loo_b)]}
    arms["share_of_B_above_1"] = float(np.mean([r["ratio_b"] > 1 for r in per if r["era"] in C.IS_ERAS]))
    decisive = max(x for x in (dec["p_a_at_1.2"], dec["q_b_low_at_1.5"]) if x is not None) if dec["p_a_at_1.2"] is not None else None
    out = {"llm_in_sample": {"rr_a": rr_a, "rr_b": rr_b, "decision": dec, "bootstrap": bt, "qmle_a_vs_1.2": qa, "qmle_b_vs_1.5": qb, "eras": eras,
                             "meetings": int((is_sel & both).sum()), "verdict": is_v, "decisive_p": decisive},
           "clean_holdout": {"rr_a": rr_a_ho, "rr_b": rr_b_ho, "decision": dho, "bootstrap": ST.boot(pmA, pmB, ho_sel, 2000, C.SEED + 9),
                             "meetings": [a[1] for a, k in zip(an, ho_sel & both, strict=True) if k], "verdict": ho_v},
           "overall": ov, "arms": arms}
    C.save("res.json", out)
    return out


if __name__ == "__main__":
    main()
