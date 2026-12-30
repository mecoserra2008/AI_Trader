"""RELGAP tests (block RELGAP in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
premise.json exists with every check passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name relgap --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.relgap.run [etf es bn]

etf: MEC-RELGAP-ETF (Q per segment A / B / gap / HO; arms) -> res_etf.json
es:  MEC-REL0830-ES (winsorised RR per segment IS / HO; arms) -> res_es.json
bn:  AUD-D2-RELHR (winsorised RR per era E1 / E2 / E3 / HO; arms) -> res_bn.json

Decision rule per segment (registered): relgap.stats.calib_rule against relgap.placebo's reference (2,000 placebo draws with
the boundary multiplier injected). The bootstrap bounds (lb95 / ub95, p_boot) and the delta-method p are companions.
"""

from __future__ import annotations

import math
import sys

import numpy as np

from . import common as C
from . import data as DA
from . import placebo as PL
from . import premise as PR
from . import stats as ST


def _two(is_v: str, ho: dict) -> tuple[str, str]:
    """HO row (STD segment logic): supports iff llm_in_sample supports and HO passes; contradicts iff HO fails."""
    hv = "supports" if (is_v == "supports" and ho.get("pass")) else ("contradicts" if ho.get("fail") else "inconclusive")
    ov = "supports" if is_v == hv == "supports" else ("contradicts" if "contradicts" in (is_v, hv) else "inconclusive")
    return hv, ov


def _slim(r: dict) -> dict:
    return {k: r.get(k) for k in ("Q", "rr", "lb95", "ub95", "p", "p_an", "rel_days", "releases", "pairs", "verdict")}


# ================================================================================================================ ETF
def _q_seg(tabs: dict, reld: set, lo: str, hi: str, seed: int, n_boot: int = C.N_BOOT_Q, rel_kinds=("weekday",), calib: bool = False) -> dict:
    D = DA.etf_design(tabs, lo, hi, reld, rel_kinds=rel_kinds)
    if D.get("n", 0) == 0:
        return {"Q": None, "verdict": "inconclusive"}
    r = ST.q_test(DA.month_totals(D), n_boot=n_boot, seed=seed)
    r["boot_verdict"] = r.get("verdict")
    if calib and r.get("Q") is not None:
        ref = PL.q_stats(D, (1.0,), C.N_REF, seed + 500)["stats"][1.0]
        cr = ST.calib_rule(r["Q"], ref, r["Q"] > C.Q_BAR)
        r.update({k: cr[k] for k in cr if k not in ("pass", "fail", "verdict")})
        r.update({"pass": cr["pass"], "fail": cr["fail"], "verdict": cr["verdict"]})
    elif calib:
        r.update({"pass": False, "fail": False})
    return r


def etf() -> dict:
    C.gate()
    from ai_trader.research.tflong import data as TD

    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    tabs = {s: DA.etf_rows(s) for s in C.ETFS}
    segs = {}
    for i, (seg, (lo, hi)) in enumerate(C.ETF_SEGS.items()):
        segs[seg] = _q_seg(tabs, reld, lo, hi, C.SEED + 1 + i, calib=True)
        C.log("etf", seg, {k: segs[seg].get(k) for k in ("Q", "lb95", "ub95", "p_cal", "p_low_cal", "rel_days", "verdict")})
    is_v = ST.eras_verdict(segs, ("A", "B"))
    ho_v, ov = _two(is_v, segs["HO"])
    arms: dict = {}
    for seg, (lo, hi) in C.ETF_SEGS.items():
        a: dict = {}
        a["per_etf"] = {s: _q_seg({s: tabs[s]}, reld, lo, hi, C.SEED + 40, 1000).get("Q") for s in C.ETFS}
        a["cpi_only"] = _slim(_q_seg(tabs, sets["cpi"], lo, hi, C.SEED + 41, 1000))
        a["nfp_only"] = _slim(_q_seg(tabs, sets["nfp"], lo, hi, C.SEED + 42, 1000))
        a["with_monday_post_holiday_release_rows"] = _slim(_q_seg(tabs, reld, lo, hi, C.SEED + 43, 1000, ("weekday", "monday", "post_holiday")))
        M = TD.day_matrix({s: TD.used(TD.rows(s)) for s in C.ETFS}, lo, hi)
        G = 6.5 * M["A"].sum() / M["B"].sum() if M["B"].sum() > 0 else float("nan")
        Qv = segs[seg].get("Q")
        a["G_tflong_rows"] = G
        a["allowance"] = {f"k{k}_H{h}": {"base": math.sqrt(1 + G / (k * k * h)), "release": (math.sqrt(1 + Qv * G / (k * k * h)) if Qv and Qv > 0 else None)}
                          for k in (2, 3) for h in (1, 4)}
        arms[seg] = a
    for s in C.ETF_ARMS:
        t = {s: DA.etf_rows(s)}
        arms[f"arm_{s}"] = {seg: _slim(_q_seg(t, reld, lo, hi, C.SEED + 50, 1000)) for seg, (lo, hi) in C.ETF_SEGS.items()}
    raw = {s: DA.etf_rows(s, "ext_raw") for s in ("IVV", "QQQ")}
    arms["raw_opens_IVV_QQQ"] = {seg: _slim(_q_seg(raw, reld, lo, hi, C.SEED + 51, 1000)) for seg, (lo, hi) in C.ETF_SEGS.items()}
    decisive = max(segs["A"].get("p_cal") or 1.0, segs["B"].get("p_cal") or 1.0)
    dec_an = max(segs["A"].get("p_an") or 1.0, segs["B"].get("p_an") or 1.0)
    out = {"segments": segs, "llm_in_sample": {"verdict": is_v, "decisive_p": decisive, "decisive_p_analytic": dec_an},
           "clean_holdout": {"verdict": ho_v}, "overall": ov, "arms": arms}
    C.save("res_etf.json", out)
    C.log("etf verdicts", is_v, ho_v, ov)
    return out


# ================================================================================================================ RR helper
def _rr_seg(Xd, pos, an, med, h0, h1, seed, pool, evd, unit_ok=None, first=None, calib=True, n_boot=C.N_BOOT_RR, min_rel=C.MIN_RELEASES) -> dict:
    pm = DA.pairs_matrix(Xd, pos, an, unit_ok, first, med, C.CAP_K if med is not None else None)
    r = ST.rr_test(pm["N"], pm["D"], h0, h1, n_boot, seed, min_rel=min_rel, pairs=pm["pairs"])
    r["boot_verdict"] = r.get("verdict")
    if calib:
        if r.get("rr") is None:
            r.update({"pass": False, "fail": False})
        else:
            uo_row = unit_ok[0] if unit_ok is not None and len(unit_ok) else None
            ref = PL.rr_stats(Xd, pos, an, pool, evd, (h0,), C.N_REF, seed + 500, uo_row, first, med, C.CAP_K if med is not None else None)["stats"][h0]
            cr = ST.calib_rule(r["rr"], ref, r["rr"] >= h1)
            r.update({k: cr[k] for k in cr if k not in ("pass", "fail", "verdict")})
            r.update({"pass": cr["pass"], "fail": cr["fail"], "verdict": cr["verdict"]})
    r["_pm"] = pm
    return r


def _pop(r: dict) -> dict:
    r = dict(r)
    r.pop("_pm", None)
    return r


# ================================================================================================================ ES / NQ
def es() -> dict:
    C.gate()
    rel = PR.es_rel(C.releases())
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    evd = C.event_days()
    FA = PR.es_inputs(mask=False)
    FB = DA.fut_array(FA["fp"], C.ES_HOUR_AFTER)
    FB["med"] = DA.trailing_median(FB["X"], np.array([d in reld for d in FB["days"]]), C.MED_WINDOW, C.MED_MIN)
    es_days = [d for d in FA["days"] if d < "2026-12-23" and np.isfinite(FA["X"][FA["pos"][d]]).any()]
    pool = PL.pool(es_days, reld, evd, nyse_only=True)
    segs, arms = {}, {}
    for i, (seg, (lo, hi)) in enumerate(C.ES_SEGS.items()):
        an = DA.anchors_for(rel, evd, lo, hi)
        r = _rr_seg(FA["X"], FA["pos"], an, FA["med"], C.RR_H0_ES, C.RR_H1_ES, C.SEED + 10 + i, pool, evd)
        pm = r["_pm"]
        segs[seg] = _pop(r)
        C.log("es", seg, {k: r.get(k) for k in ("rr", "lb95", "ub95", "p_cal", "p_low_cal", "releases", "verdict")})
        a: dict = {}
        a["uncapped"] = _slim(_pop(_rr_seg(FA["X"], FA["pos"], an, None, C.RR_H0_ES, C.RR_H1_ES, C.SEED + 59, pool, evd, calib=False, n_boot=2000)))
        for j, s in enumerate(C.FUTURES):
            a[f"inst_{s}"] = _slim(_pop(_rr_seg(FA["X"][:, [j]], FA["pos"], an, FA["med"][:, [j]], C.RR_H0_ES, C.RR_H1_ES, C.SEED + 60, pool, evd,
                                                calib=False, n_boot=2000)))
        a["bar_after_0900"] = _slim(_pop(_rr_seg(FB["X"], FB["pos"], an, FB["med"], C.RR_H0_ES, C.RR_H1_ES, C.SEED + 61, pool, evd, calib=False, n_boot=2000)))
        for k in ("cpi", "nfp"):
            ak = [x for x in an if x[1] in sets[k]]
            a[k] = _slim(_pop(_rr_seg(FA["X"], FA["pos"], ak, FA["med"], C.RR_H0_ES, C.RR_H1_ES, C.SEED + 62, pool, evd, calib=False, n_boot=2000, min_rel=4)))
        rr = r.get("rr")
        a["allowance"] = {"1h_stop_over_release_bar": math.sqrt(rr) if rr and rr > 0 else None, "4h_stop_with_one_release_bar": math.sqrt((3 + rr) / 4) if rr and rr > 0 else None}
        a["release_dates"] = [x[1] for x, n in zip(an, pm["pairs"], strict=True) if n > 0]
        a["per_release"] = [{"ds": x[1], "N": float(pm["N"][e]), "D": float(pm["D"][e])} for e, x in enumerate(an) if pm["pairs"][e] > 0]
        arms[seg] = a
    is_v = "supports" if segs["IS"].get("pass") else ("contradicts" if segs["IS"].get("fail") else "inconclusive")
    ho_v, ov = _two(is_v, segs["HO"])
    out = {"segments": segs, "llm_in_sample": {"verdict": is_v, "decisive_p": segs["IS"].get("p_cal"), "decisive_p_analytic": segs["IS"].get("p_an")},
           "clean_holdout": {"verdict": ho_v}, "overall": ov, "arms": arms}
    C.save("res_es.json", out)
    C.log("es verdicts", is_v, ho_v, ov)
    return out


# ================================================================================================================ bn1h
def _hour_matrix(P: dict, hh: int, mm: int, after: int = 0) -> np.ndarray:
    from datetime import UTC, datetime

    X = np.full((len(P["days"]), len(P["syms"])), np.nan)
    for i, d in enumerate(P["days"]):
        h = datetime.fromtimestamp(C.et_ms(d, hh, mm) // C.H1 * 3600, UTC).hour + after
        if h in P["X"]:
            X[i] = P["X"][h][i]
    return X


def _utc_clock_pairs(P: dict, an: list, uo, first, med) -> dict:
    """D2GATE's clock arm: baseline bars at the release's UTC hour (not the ET hour) on the baseline dates."""
    from datetime import UTC, datetime

    N = np.zeros(len(an))
    D = np.zeros(len(an))
    pairs = np.zeros(len(an), np.int64)
    for e, a in enumerate(an):
        h = datetime.fromtimestamp(a[0] // C.H1 * 3600, UTC).hour
        pm = DA.pairs_matrix(P["X"][h], P["pos"], [a], uo[[e]] if uo is not None else None, first, med, C.CAP_K)
        N[e], D[e], pairs[e] = pm["N"][0], pm["D"][0], pm["pairs"][0]
    return {"N": N, "D": D, "pairs": pairs}


def bn() -> dict:
    C.gate()
    rel = C.releases()
    fomc = C.releases(("fomc",))
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    evd = C.event_days()
    P = PR.bn_inputs(mask=False)
    Xet, med = P["Xet"], P["med"]
    excl = np.array([d in reld for d in P["days"]])
    Xaf = _hour_matrix(P, 8, 30, 1)
    med_af = DA.trailing_median(Xaf, excl, C.MED_WINDOW, C.MED_MIN)
    Xfo = _hour_matrix(P, 14, 0)
    fod = set(fomc["ds"].to_list())
    med_fo = DA.trailing_median(Xfo, np.array([d in fod for d in P["days"]]), C.MED_WINDOW, C.MED_MIN)
    bn_days = [d for d in P["days"] if np.isfinite(Xet[P["pos"][d]]).any()]
    pool = PL.pool(bn_days, reld, evd, nyse_only=False)
    segs, arms = {}, {}
    syms = np.array(P["syms"])
    for i, (seg, (lo, hi)) in enumerate(C.BN_SEGS.items()):
        an = DA.anchors_for(rel, evd, lo, hi)
        uo = PR.bn_unit_ok(P, seg, len(an))
        r = _rr_seg(Xet, P["pos"], an, med, C.RR_H0_BN, C.RR_H1_BN, C.SEED + 20 + i, pool, evd, uo, P["first_ms"])
        pm = r["_pm"]
        r["units"] = int(uo[0].sum()) if len(an) else 0
        segs[seg] = _pop(r)
        C.log("bn", seg, {k: r.get(k) for k in ("rr", "lb95", "ub95", "p_cal", "p_low_cal", "releases", "pairs", "verdict")})
        a: dict = {}
        kw = {"calib": False, "n_boot": 2000}
        a["uncapped"] = _slim(_pop(_rr_seg(Xet, P["pos"], an, None, C.RR_H0_BN, C.RR_H1_BN, C.SEED + 69, pool, evd, uo, P["first_ms"], **kw)))
        sel = np.isin(syms, ["BTCUSDT", "ETHUSDT"])
        a["btc_eth"] = _slim(_pop(_rr_seg(Xet[:, sel], P["pos"], an, med[:, sel], C.RR_H0_BN, C.RR_H1_BN, C.SEED + 70, pool, evd, uo[:, sel],
                                          P["first_ms"][sel], **kw)))
        a["bar_after"] = _slim(_pop(_rr_seg(Xaf, P["pos"], an, med_af, C.RR_H0_BN, C.RR_H1_BN, C.SEED + 71, pool, evd, uo, P["first_ms"], **kw)))
        for k in ("cpi", "nfp"):
            idx = [j for j, x in enumerate(an) if x[1] in sets[k]]
            a[k] = _slim(_pop(_rr_seg(Xet, P["pos"], [an[j] for j in idx], med, C.RR_H0_BN, C.RR_H1_BN, C.SEED + 72, pool, evd,
                                      uo[idx] if idx else None, P["first_ms"], min_rel=4, **kw)))
        pu = _utc_clock_pairs(P, an, uo, P["first_ms"], med)
        a["utc_clock_matching"] = _slim(ST.rr_test(pu["N"], pu["D"], C.RR_H0_BN, C.RR_H1_BN, 2000, C.SEED + 73, pairs=pu["pairs"]))
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mb = np.nanmedian(pm["bbar"], axis=0)
        sc = np.where(np.isfinite(mb) & (mb > 0), mb, np.nan)
        a["equal_coin_weight"] = _slim(ST.rr_test(np.nansum(pm["r0"] / sc, axis=1), np.nansum(pm["bbar"] / sc, axis=1), C.RR_H0_BN, C.RR_H1_BN,
                                                  2000, C.SEED + 74, pairs=pm["pairs"]))
        af = DA.anchors_for(fomc, evd, lo, hi)
        a["fomc_statement_bar"] = _slim(_pop(_rr_seg(Xfo, P["pos"], af, med_fo, C.RR_H0_BN, C.RR_H1_BN, C.SEED + 75, pool, evd,
                                                     PR.bn_unit_ok(P, seg, len(af)), P["first_ms"], min_rel=4, **kw)))
        a["per_release"] = [{"ds": x[1], "N": float(pm["N"][e]), "D": float(pm["D"][e]), "pairs": int(pm["pairs"][e])} for e, x in enumerate(an) if pm["pairs"][e] > 0]
        arms[seg] = a
    is_v = ST.eras_verdict(segs, ("E1", "E2", "E3"))
    ho_v, ov = _two(is_v, segs["HO"])
    decisive = max(segs[e].get("p_cal") or 1.0 for e in ("E1", "E2", "E3"))
    dec_an = max(segs[e].get("p_an") or 1.0 for e in ("E1", "E2", "E3"))
    out = {"segments": segs, "llm_in_sample": {"verdict": is_v, "decisive_p": decisive, "decisive_p_analytic": dec_an},
           "clean_holdout": {"verdict": ho_v}, "overall": ov, "arms": arms, "coins": len(P["syms"])}
    C.save("res_bn.json", out)
    C.log("bn verdicts", is_v, ho_v, ov)
    return out


if __name__ == "__main__":
    for st in sys.argv[1:] or ["etf", "es", "bn"]:
        globals()[st]()
