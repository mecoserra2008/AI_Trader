"""D2SCOPE tests (block D2SCOPE in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
premise.json exists with every check passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name d2scope --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.d2scope.run [fomc nfp cost]

fomc: REP-D2FOMC-BN1H (pooled IS with the era clause; HO; arms) -> res_fomc.json
nfp:  PH-D2-NFP-2020 (Deribit BTC / ETH 2020; arms) -> res_nfp.json
cost: D-FOMCWIN-COST (d2scope.cost) -> cost.json
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np

from ai_trader.research.relgap import data as RDA
from ai_trader.research.relgap import stats as RST

from . import common as C
from . import data as DA
from . import premise as PR
from . import stats as ST


def _boot(pm: dict, sel: np.ndarray, seed: int, n_boot: int = C.N_BOOT, min_rel: int = 1) -> dict:
    N, D, pr = pm["N"][sel], pm["D"][sel], pm["pairs"][sel]
    r = RST.rr_test(N, D, C.RR_H0, C.RR_H1, n_boot, seed, min_rel=min_rel, pairs=pr)
    q = ST.qmle(N, D)
    return {k: r.get(k) for k in ("rr", "lb95", "ub95", "p", "p_an", "releases", "pairs")} | {"qmle_rr": q["rr"], "qmle_se_log": q["se_log"], "qmle_p": q["p"]}


def _sel(pm: dict, eras) -> np.ndarray:
    return np.array([e in eras for e in pm["era"]], bool) & (pm["D"] > 0)


def _ecw(pm: dict) -> tuple[np.ndarray, np.ndarray]:
    """Equal coin weights: each coin's release and baseline terms divided by its median baseline mean over the design."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mb = np.nanmedian(pm["bbar"], axis=0)
    sc = np.where(np.isfinite(mb) & (mb > 0), mb, np.nan)
    return np.nansum(pm["r0"] / sc, axis=1), np.nansum(pm["bbar"] / sc, axis=1)


def _arm(X, P, an, med, eras, seed, cap=True, n_boot=2000, ecw=False, sel_units=None) -> dict:
    Xd, first, mm = X, P["first_ms"], med
    Pu = P
    if sel_units is not None:
        Xd, first, mm = X[:, sel_units], P["first_ms"][sel_units], (med[:, sel_units] if med is not None else None)
        Pu = {"syms": [s for s, k in zip(P["syms"], sel_units, strict=True) if k], "nseg": [n for n, k in zip(P["nseg"], sel_units, strict=True) if k]}
    pm = ST.totals(Xd, P["pos"], an, DA.unit_ok_rows(Pu, an), first, mm if cap else None, C.CAP_K if cap else None)
    if ecw:
        n, d = _ecw(pm)
        pm = dict(pm)
        pm["N"], pm["D"] = n, d
    out = {}
    for name, es in (("pooled_IS", C.IS_ERAS), *((e, (e,)) for e in eras)):
        s = _sel(pm, es)
        out[name] = _boot(pm, s, seed, n_boot) if s.sum() >= 2 else {"rr": None, "releases": int(s.sum())}
    return out


def fomc() -> dict:
    C.gate()
    P = DA.bn_panel()
    S = PR.sets()
    D = PR.design_bn(P, C.TARGET_BAR)
    X, med = D["X"], D["med"]

    def uo_fn(pa):
        return DA.unit_ok_rows(P, pa)

    an = D["an_is"] + D["an_ho"]
    pm = ST.totals(X, P["pos"], an, uo_fn(an), P["first_ms"], med)
    rr = ST.rr_by(pm, C.IS_ERAS, C.MIN_REL_IS)
    er = ST.era_rrs(pm)
    sim = ST.placebo_stats(X, P["pos"], D["an_is"], D["pool"], D["evd"], (C.RR_H0,), C.N_REF, C.SEED + 500, uo_fn, P["first_ms"], med)
    ref = sim["pooled"][C.RR_H0]
    era_refs = {e: np.array([x.get(e) if x.get(e) is not None else np.nan for x in sim["eras"][C.RR_H0]], float) for e in C.IS_ERAS}
    dec = ST.decide_primary(rr, er, ref, era_refs)
    is_boot = _boot(pm, _sel(pm, C.IS_ERAS), C.SEED + 1, min_rel=C.MIN_REL_IS)
    eras = {}
    for i, e in enumerate(C.IS_ERAS):
        s = _sel(pm, (e,))
        r = _boot(pm, s, C.SEED + 2 + i)
        cr = RST.calib_rule(er[e], era_refs[e], er[e] is not None and er[e] >= C.RR_H1)
        eras[e] = r | {"p_cal": cr["p_cal"], "p_low_cal": cr["p_low_cal"], "meetings": [a[1] for a, k in zip(an, s, strict=True) if k]}
    C.log("fomc IS", rr, er, {k: dec[k] for k in ("p_cal", "p_low_cal", "verdict")}, {k: is_boot[k] for k in ("lb95", "ub95")})
    # holdout
    s_ho = _sel(pm, ("HO",))
    rr_ho = float(pm["N"][s_ho].sum() / pm["D"][s_ho].sum()) if s_ho.sum() >= C.MIN_REL_HO else None
    sh = ST.placebo_stats(X, P["pos"], D["an_ho"], D["pool"], D["evd"], (C.RR_H0,), C.N_REF, C.SEED + 600, uo_fn, P["first_ms"], med,
                          eras=None, min_rel=C.MIN_REL_HO)
    dho = ST.decide_simple(rr_ho, sh["pooled"][C.RR_H0])
    ho_boot = _boot(pm, s_ho, C.SEED + 9)
    is_v = dec["verdict"]
    ho_v = "supports" if (is_v == "supports" and dho["pass"]) else ("contradicts" if dho["fail"] else "inconclusive")
    ov = "supports" if is_v == ho_v == "supports" else ("contradicts" if "contradicts" in (is_v, ho_v) else "inconclusive")
    C.log("fomc HO", rr_ho, {k: dho[k] for k in ("p_cal", "p_low_cal", "verdict")}, is_v, ho_v, ov)
    # arms (no verdict weight)
    arms: dict = {}
    eras_all = (*C.IS_ERAS, "HO")
    an_all = an
    for h in (14, 16):
        excl = np.array([d in S["fomc"] for d in P["days"]])
        mh = RDA.trailing_median(P["X"][h], excl, C.MED_WINDOW, C.MED_MIN)
        arms[f"bar_{h}00_et"] = _arm(P["X"][h], P, an_all, mh, eras_all, C.SEED + 40 + h)
    arms["bar_1500_uncapped"] = _arm(X, P, an_all, None, eras_all, C.SEED + 60, cap=False)
    sel = np.isin(np.array(P["syms"]), ["BTCUSDT", "ETHUSDT"])
    arms["btc_eth_equal_weight"] = _arm(X, P, an_all, med, eras_all, C.SEED + 61, ecw=True, sel_units=sel)
    arms["equal_coin_weight_all"] = _arm(X, P, an_all, med, eras_all, C.SEED + 62, ecw=True)
    arms["per_meeting"] = [{"ds": a[1], "era": e, "N": float(n), "D": float(d), "pairs": int(p), "ratio": (float(n / d) if d > 0 else None)}
                           for a, e, n, d, p in zip(an, pm["era"], pm["N"], pm["D"], pm["pairs"], strict=True) if p > 0]
    lo = {}
    ks = [i for i, p in enumerate(pm["pairs"]) if p > 0 and pm["era"][i] in C.IS_ERAS]
    for i in ks:
        k2 = [j for j in ks if j != i]
        lo[an[i][1]] = float(pm["N"][k2].sum() / pm["D"][k2].sum())
    arms["leave_one_meeting_out_IS"] = {"min": min(lo.values()), "max": max(lo.values()), "by": lo}
    arms["allowance_4h_stop_over_the_bar"] = {"IS": math.sqrt(1 + (rr - 1) / 4) if rr and rr > 0 else None,
                                              "HO": math.sqrt(1 + (rr_ho - 1) / 4) if rr_ho and rr_ho > 0 else None}
    out = {"llm_in_sample": {"rr": rr, "era_rr": er, "decision": dec, "bootstrap": is_boot, "eras": eras, "verdict": is_v,
                             "decisive_p": dec["p_cal"], "decisive_p_analytic": is_boot["qmle_p"]},
           "clean_holdout": {"rr": rr_ho, "decision": dho, "bootstrap": ho_boot, "verdict": ho_v,
                             "meetings": [a[1] for a, k in zip(an, s_ho, strict=True) if k]},
           "overall": ov, "arms": arms, "coins": len(P["syms"])}
    C.save("res_fomc.json", out)
    return out


def nfp() -> dict:
    C.gate()
    Pd = DA.deribit_panel()
    Dd = PR.design_db(Pd)
    X, med = Dd["X"], Dd["med"]

    def one(an, seed, Xd=X, md=med, cap=True, calib=True):
        pm = RDA.pairs_matrix(Xd, Pd["pos"], an, None, None, md if cap else None, C.CAP_K if cap else None)
        s = pm["D"] > 0
        rr = float(pm["N"][s].sum() / pm["D"][s].sum()) if s.sum() >= C.MIN_REL_NFP else None
        r = {"rr": rr, "boot": _boot({"N": pm["N"], "D": pm["D"], "pairs": pm["pairs"]}, s, seed, C.N_BOOT if calib else 2000),
             "releases": [a[1] for a, k in zip(an, s, strict=True) if k],
             "per_release": [{"ds": a[1], "N": float(n), "D": float(d), "pairs": int(p)} for a, n, d, p in zip(an, pm["N"], pm["D"], pm["pairs"], strict=True) if p > 0]}
        if calib:
            sim = ST.placebo_stats(Xd, Pd["pos"], an, Dd["pool"], Dd["evd"], (C.RR_H0,), C.N_REF, seed + 500, None, None, md,
                                   eras=None, min_rel=C.MIN_REL_NFP)
            r["decision"] = ST.decide_simple(rr, sim["pooled"][C.RR_H0])
        return r

    main = one(Dd["an"], C.SEED + 700)
    v = main["decision"]["verdict"]
    C.log("nfp2020", main["rr"], {k: main["decision"][k] for k in ("p_cal", "p_low_cal", "verdict")}, {k: main["boot"][k] for k in ("lb95", "ub95")})
    arms = {"cpi_2020": one(Dd["an_cpi"], C.SEED + 710, calib=False), "uncapped": one(Dd["an"], C.SEED + 711, cap=False, calib=False),
            "btc_only": one(Dd["an"], C.SEED + 712, X[:, [0]], med[:, [0]], calib=False), "eth_only": one(Dd["an"], C.SEED + 713, X[:, [1]], med[:, [1]], calib=False)}
    # the bar after (09:00 ET; descriptive)
    tm = np.array([C.et_ms(d, 8, 30) // C.H1 * C.H1 + C.H1 for d in Pd["days"]], np.int64)
    cols = []
    for inst in C.DERIBIT.values():
        b = DA.deribit_bars(inst)
        t = b["ts"].to_numpy().astype(np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.log(b["close"].to_numpy() / b["open"].to_numpy()) ** 2
        i = np.searchsorted(t, tm)
        ic = np.minimum(i, len(t) - 1)
        hit = (i < len(t)) & (t[ic] == tm)
        vv = np.where(hit, r2[ic], np.nan)
        cols.append(np.where(np.isfinite(vv), vv, np.nan))
    Xa = np.column_stack(cols)
    S = PR.sets()
    ma = RDA.trailing_median(Xa, np.array([d in (S["cpi"] | S["nfp"]) for d in Pd["days"]]), C.MED_WINDOW, C.MED_MIN)
    arms["bar_after_0900"] = one(Dd["an"], C.SEED + 714, Xa, ma, calib=False)
    out = {"llm_in_sample": main | {"verdict": v, "decisive_p": main["decision"]["p_cal"], "decisive_p_analytic": main["boot"]["qmle_p"]},
           "arms": arms, "relgap_nfp_arm_seen": {"E1": 0.73, "E2": 2.01, "E3": 1.24, "HO": 1.28}}
    C.save("res_nfp.json", out)
    return out


def cost() -> dict:
    from . import cost as CO

    return CO.run()


if __name__ == "__main__":
    for st in sys.argv[1:] or ["fomc", "nfp", "cost"]:
        globals()[st]()
