"""ALTD2 test (block ALTD2 in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
premise.json exists with every check passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name altd2 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.altd2.run

MEC-D2FOMC-ALT1M: pooled IS RR_B (+90 .. +120) of the equal-weight alt basket's 5m RV against the same-month placebo reference at
1.2 (2,000 draws, seed SEED + 500; era references from the same draws), the holdout against its own 2,000 draws (seed SEED +
600); companions (p at 1.5, meeting-cluster bootstrap B 10,000 seed SEED + 1, QMLE z); arms (no verdict weight) -> res.json.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as DA
from . import premise as PR
from . import stats as ST


def _arm(X, D, an, uo_fn=ST.seg_col_ok, cap=True, seed=0, ref_seed=None, is_min=2) -> dict:
    med = ST.med_for(X, D["days"], D["S"]["fomc"])
    pm = ST.totals(X, D["pos"], an, med, uo_fn, cap=cap)
    out = {"pooled_IS": ST.rr_sel(pm, C.IS_ERAS, is_min), "meetings_IS": int(sum(1 for i, e in enumerate(pm["era"]) if e in C.IS_ERAS and pm["D"][i] > 0))}
    for e in C.SEGS:
        out[e] = ST.rr_sel(pm, (e,), 1)
    sel = np.array([e in C.IS_ERAS for e in pm["era"]], bool)
    b = ST.boot(pm, sel, 2000, seed)
    out["IS_band90"] = [b.get("lb90"), b.get("ub90")]
    if ref_seed is not None:
        an_is = [a for a in an if C.era_of(a[0]) in C.IS_ERAS]
        sim = ST.placebo(X, D["pos"], an_is, D["pool"], D["evd"], med, (C.H0,), C.N_REF, ref_seed, C.MIN_REL_IS, uo_fn=uo_fn, era_effects=())
        out["p_high_at_1.2"] = ST.p_high(out["pooled_IS"], sim["rr"][C.H0])
        out["q_low_at_1.2"] = ST.p_low(out["pooled_IS"], sim["rr"][C.H0])
    out["per_meeting"] = [{"ds": a[1], "era": e, "ratio": float(n / d) if d > 0 else None} for a, e, n, d in zip(an, pm["era"], pm["N"], pm["D"], strict=True) if d > 0]
    return out


def main() -> dict:
    C.gate()
    K = DA.cached("binance")
    D = PR.design(K, masked=False)
    D["days"] = K["days"]
    X, med = D["X"][("basket", "B")], D["med"][("basket", "B")]
    an = D["an_is"] + D["an_ho"]
    pm = ST.totals(X, D["pos"], an, med)
    is_sel = np.array([e in C.IS_ERAS for e in pm["era"]], bool)
    n_is = int((is_sel & (pm["D"] > 0)).sum())
    rr = ST.rr_sel(pm, C.IS_ERAS, C.MIN_REL_IS)
    sim = ST.placebo(X, D["pos"], D["an_is"], D["pool"], D["evd"], med, (C.H0, C.H_HI), C.N_REF, C.SEED + 500, C.MIN_REL_IS,
                     era_effects=(C.H0, C.H_HI))
    eras = {e: ST.rr_sel(pm, (e,), 1) for e in C.IS_ERAS}
    dec = ST.decide(rr, sim["rr"][C.H0], eras, {e: sim["era"][C.H0][e] for e in C.IS_ERAS}, n_is)
    era_tab = {e: {"rr_b": eras[e], "meetings": int(sum(1 for i, x in enumerate(pm["era"]) if x == e and pm["D"][i] > 0)),
                   "q_low_at_1.2": ST.p_low(eras[e], sim["era"][C.H0][e]), "p_high_at_1.2": ST.p_high(eras[e], sim["era"][C.H0][e]),
                   "p_high_at_1.5": ST.p_high(eras[e], sim["era"][C.H_HI][e]),
                   "boot": ST.boot(pm, np.array([x == e for x in pm["era"]], bool), 2000, C.SEED + 10 + C.IS_ERAS.index(e))} for e in C.IS_ERAS}
    comp = {"p_high_at_1.5": ST.p_high(rr, sim["rr"][C.H_HI]), "q_low_at_1.5": ST.p_low(rr, sim["rr"][C.H_HI]),
            "bootstrap": ST.boot(pm, is_sel, C.N_BOOT, C.SEED + 1), "qmle_vs_1.2": ST.qmle(pm["N"][is_sel], pm["D"][is_sel], C.H0)}
    is_v = dec["verdict"]
    C.log("IS", rr, n_is, {k: dec[k] for k in ("p_high_at_1.2", "q_low_at_1.2", "era_q_low_at_1.2", "verdict")})
    # holdout
    ho_sel = np.array([e == "HO" for e in pm["era"]], bool)
    n_ho = int((ho_sel & (pm["D"] > 0)).sum())
    rr_ho = ST.rr_sel(pm, ("HO",), C.MIN_REL_HO)
    sh = ST.placebo(X, D["pos"], D["an_ho"], D["pool"], D["evd"], med, (C.H0,), C.N_REF, C.SEED + 600, C.MIN_REL_HO, eras=None, era_effects=())
    dho = ST.decide(rr_ho, sh["rr"][C.H0], None, None, n_ho, C.MIN_REL_HO)
    ho_v = "supports" if (is_v == "supports" and dho["pass"]) else ("contradicts" if dho["fail"] else "inconclusive")
    ov = "supports" if is_v == ho_v == "supports" else ("contradicts" if "contradicts" in (is_v, ho_v) else "inconclusive")
    C.log("HO", rr_ho, n_ho, dho["verdict"], is_v, ho_v, ov)
    # arms (no verdict weight)
    mem100 = DA.members(K, D["fi"], 1.0)
    eth = K["syms"].index("ETHUSDT")
    arms = {"A_60_90": _arm(D["X"][("basket", "A")], D, an, seed=C.SEED + 40, ref_seed=C.SEED + 700),
            "PC_30_60": _arm(D["X"][("basket", "PC")], D, an, seed=C.SEED + 41),
            "B_uncapped": _arm(X, D, an, cap=False, seed=C.SEED + 42),
            "B_basket_100pct": _arm(DA.basket_matrix(K, mem100, "B"), D, an, seed=C.SEED + 43, ref_seed=C.SEED + 701),
            "B_ETH_alone": _arm(DA.coin_matrix(K, "B", [eth]), D, an, uo_fn=None, seed=C.SEED + 44, ref_seed=C.SEED + 702),
            "A_ETH_alone": _arm(DA.coin_matrix(K, "A", [eth]), D, an, uo_fn=None, seed=C.SEED + 45),
            "B_coin_panel": _arm(D["X"][("coins", "B")], D, an, uo_fn=ST.members_ok(D["mem"], D["units"]), seed=C.SEED + 46)}
    arms["B_basket_100pct"]["members"] = {s: len(v) for s, v in mem100.items()}
    # Bybit public 1m (ix) over the holdout meetings it covers (venue arm)
    Kx = DA.cached("ix")
    posx = {d: i for i, d in enumerate(Kx["days"])}
    an_x = [a for a in D["an_ho"] if a[1] in posx]
    memx = DA.members(Kx, {"HO": [posx[a[1]] for a in an_x]}, C.MEMBER_SHARE)["HO"]
    Xx = DA.window_rv(DA.basket_bars(Kx["R"], memx, DA.warm(Kx)), "B")[:, None]
    medx = ST.med_for(Xx, Kx["days"], D["S"]["fomc"])
    pmx = ST.totals(Xx, posx, an_x, medx, None)
    bin_same = ST.rr_sel(pm, ("HO",), 1, keep=np.array([a[1] in {b[1] for b in an_x} for a in an], bool))
    arms["B_bybit_ix_HO"] = {"meetings": [a[1] for a, d in zip(an_x, pmx["D"], strict=True) if d > 0], "members": len(memx),
                             "rr_bybit": ST.rr_sel(pmx, None, 1), "rr_binance_same_meetings": bin_same}
    per = [{"ds": a[1], "era": e, "ratio_b": float(n / d)} for a, e, n, d in zip(an, pm["era"], pm["N"], pm["D"], strict=True) if d > 0]
    arms["per_meeting_B"] = per
    ks = [i for i, e in enumerate(pm["era"]) if e in C.IS_ERAS and pm["D"][i] > 0]
    loo = [float(pm["N"][[j for j in ks if j != i]].sum() / pm["D"][[j for j in ks if j != i]].sum()) for i in ks]
    arms["leave_one_meeting_out_IS"] = [min(loo), max(loo)]
    arms["leave_one_out_min_meeting"] = an[ks[int(np.argmin(loo))]][1]
    arms["share_of_B_above_1"] = float(np.mean([r["ratio_b"] > 1 for r in per if r["era"] in C.IS_ERAS]))
    arms["median_meeting_ratio_IS"] = float(np.median([r["ratio_b"] for r in per if r["era"] in C.IS_ERAS]))
    out = {"llm_in_sample": {"rr_b": rr, "decision": dec, "eras": era_tab, "companions": comp, "meetings": n_is, "verdict": is_v,
                             "decisive_p": dec["p_high_at_1.2"]},
           "clean_holdout": {"rr_b": rr_ho, "decision": dho, "bootstrap": ST.boot(pm, ho_sel, 2000, C.SEED + 9),
                             "meetings": [a[1] for a, k, d in zip(an, ho_sel, pm["D"], strict=True) if k and d > 0], "verdict": ho_v},
           "overall": ov, "members": {s: len(v) for s, v in D["mem"].items()}, "arms": arms}
    C.save("res.json", out)
    return out


if __name__ == "__main__":
    main()
