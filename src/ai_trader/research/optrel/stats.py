"""OPTREL statistics (frozen at the premise commit). FOMCX's REP-IEV-CPI construction (fomcx.stats, frozen), applied per kind.

Per event: lev = ln w1(D) - mean ln w1(matched). Per segment: mean lev over events; event bootstrap of the mean (B 10,000) for
the companion band (lb90 / ub90 = 5 / 95 % quantiles). Calibrated rule (PS-1(d)): the design null draws, per event, one of its
matched days as the pseudo event against its other matched days (fomcx.stats.pseudo_mean, 20,000 reps); a segment passes iff
mean lev > 0 and mean lev > the null's 95th percentile (pass_q95); fails iff mean lev < the 5th percentile of an independent
null draw (fail_q05). p_cal = (1 + #{null mean >= mean lev}) / (reps + 1).
llm_in_sample supports iff E1, E2 and E3 each pass (each with >= 5 events); contradicts iff any IS era fails; else inconclusive.
clean_holdout (>= 2 events) supports iff llm_in_sample supports and HO passes; contradicts iff HO fails; else inconclusive.
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.fomcx import stats as FS

from . import common as C

KIND_IX = {"nfp": 0, "cpi": 1, "pool": 2}
SEG_IX = {"E1": 0, "E2": 1, "E3": 2, "HO": 3, "A2020": 4}


def thr_seed(kind: str, seg: str) -> int:
    return C.SEED + 1000 * KIND_IX[kind] + 100 * SEG_IX[seg]


def thresholds(q: list[dict], kind: str, seg: str, reps: int = C.REPS_CAL) -> tuple[dict, np.ndarray]:
    s = thr_seed(kind, seg)
    d0 = FS.pseudo_mean(q, 0.0, reps, s)
    if not len(d0):
        return {"pass_q95": None, "fail_q05": None, "n_pass_dist": 0, "n_fail_dist": 0}, d0
    return FS.thresholds(d0, FS.pseudo_mean(q, 0.0, reps, s + 1)), d0


def seg_rule(q: list[dict], kind: str, seg: str, min_ev: int, key: str = "lev", nb: int = C.N_BOOT) -> dict:
    r = FS.mean_rule([x[key] for x in q], nb, C.SEED + 7 + thr_seed(kind, seg) % 1000)
    r["events"] = {str(x["event"]): x[key] for x in q}
    r["n_matched_mean"] = float(np.mean([len(x["wm"]) for x in q])) if q else None
    r["boot_pass"], r["boot_fail"] = r.pop("pass"), r.pop("fail")
    if len(q) < 2 or key != "lev":
        r.update({"pass": False, "fail": False, "p_cal": None, "thr": None})
        return r
    t, d0 = thresholds(q, kind, seg)
    r["thr"] = t
    ps, fl = FS.cal_flags(r["mean"], t, 0.0)
    r["pass"] = bool(ps and len(q) >= min_ev)
    r["fail"] = bool(fl and len(q) >= min_ev)
    r["p_cal"] = float((1 + np.sum(d0 >= r["mean"])) / (len(d0) + 1))
    return r


def verdict(R: dict) -> dict:
    a_pass = all(R[e]["pass"] for e in C.IS_ERAS)
    a_fail = any(R[e]["fail"] for e in C.IS_ERAS)
    ho = R.get("HO") or {"pass": False, "fail": False, "n": 0}
    va, vb = FS.two_part(a_pass, a_fail, bool(ho["pass"]) and ho["n"] >= C.MIN_EV_HO, bool(ho["fail"]) and ho["n"] >= C.MIN_EV_HO)
    p_is = max((R[e]["p_cal"] if R[e]["p_cal"] is not None else 1.0) for e in C.IS_ERAS)   # intersection-union
    return {"llm_in_sample": va, "clean_holdout": vb, "decisive_p_IS": p_is, "decisive_p_HO": ho.get("p_cal")}
