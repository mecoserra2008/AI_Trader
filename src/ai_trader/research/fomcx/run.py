"""FOMCX run (block FOMCX in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless premise.json
exists with every check passed and the pinned inputs unchanged.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fomcx.run [stats]

stats -> data/research/fomcx/res_fomcx.json (the three ids per segment / era, arms, Holm, Sidak).

Registered verdict rule (PS-1(d) amendment, D-FOMCX-P): the estimate (RR, or mean lev) is compared with the design-null
distribution built from each segment's own baseline / matched days (premise.part_c; seeds below, identical to the premise's):
pass iff estimate > q95 of the null at the H0 boundary (REP-D2FOMC-ES RR 1.2 and RR >= 1.5; MEC-FOMCDAY-ETF 1.0; REP-IEV-CPI 0)
and fail iff estimate < q05 of the null at the H1 boundary (1.5; 1.0; 0). p_cal = share of the H0-boundary null at or above the
estimate. The ideation's bootstrap bounds are reported beside it (boot_pass / boot_fail).
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import design as DE
from . import stats as ST

S0 = C.SEED + 700
SEEDS = {("ES", "IS"): S0 + 1000, ("ES", "HO"): S0 + 1050, **{("ETF", e): S0 + 2000 + 50 * i for i, e in enumerate(("E1", "E2", "GAP", "HO"))},
         **{("IEV", e): S0 + 3000 + 50 * i for i, e in enumerate(("E1", "E2", "A2020", "HO"))}}


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "per_event_ratio"}


def _cal_ratio(r: dict, q: list[dict], key: tuple, h0_inj: float, h1_inj: float, point: float, thr_reg: dict) -> dict:
    from .premise import REPS_CAL

    seed = SEEDS[key]
    d0 = ST.pseudo_ratio(q, h0_inj, REPS_CAL, seed)
    thr = ST.thresholds(d0, ST.pseudo_ratio(q, h1_inj, REPS_CAL, seed + 1))
    r["boot_pass"], r["boot_fail"] = r.pop("pass"), r.pop("fail")
    r["thr"] = thr
    r["thr_equals_premise"] = bool(abs(thr["pass_q95"] - thr_reg["pass_q95"]) < 1e-12 and abs(thr["fail_q05"] - thr_reg["fail_q05"]) < 1e-12)
    r["pass"], r["fail"] = ST.cal_flags(r["rr"], thr, point)
    r["p_cal"] = float((1 + np.sum(d0 >= r["rr"])) / (len(d0) + 1)) if r["rr"] is not None else 1.0
    return r


def es(thr: dict) -> dict:
    out: dict = {}
    pp = DE.es_pairs("primary")["pairs"]
    R = {}
    for s in ("IS", "HO"):
        q = DE.by_seg(pp, s)
        R[s] = _cal_ratio(ST.ratio_rule(q, C.RR_H0, C.RR_H1, C.N_BOOT, C.SEED + 1), q, ("ES", s), C.RR_H0, C.RR_H1, C.RR_H1, thr[s])
    va, vb = ST.two_part(R["IS"]["pass"], R["IS"]["fail"], R["HO"]["pass"], R["HO"]["fail"])
    out["primary"] = R
    out["verdict"] = {"llm_in_sample": va, "clean_holdout": vb}
    arms: dict = {}
    st = DE.es_pairs("strict")["pairs"]
    arms["strict_tfsessx_qa"] = {s: _slim(ST.ratio_rule(DE.by_seg(st, s), C.RR_H0, C.RR_H1, 2000, C.SEED + 2, False)) for s in ("IS", "HO")}
    for v in ("h15", "h14", "raw"):
        q = DE.es_pairs("primary", value=v)["pairs"]
        arms[f"value_{v}"] = {s: _slim(ST.ratio_rule(DE.by_seg(q, s), C.RR_H0, C.RR_H1, 2000, C.SEED + 3, False)) for s in ("IS", "HO")}
    for n in C.FUT:
        q = [p for p in pp if p["inst"] == n]
        arms[f"only_{n}"] = {s: _slim(ST.ratio_rule(DE.by_seg(q, s), C.RR_H0, C.RR_H1, 2000, C.SEED + 4, False)) for s in ("IS", "HO")}
    q = DE.es_pairs("primary", names=C.ETF1H)["pairs"]
    arms["etf1h_1330_1600_raw"] = {s: _slim(ST.ratio_rule(DE.by_seg(q, s), C.RR_H0, C.RR_H1, 2000, C.SEED + 5, False)) for s in ("IS", "HO")}
    from . import later as LA

    lr = LA.read(dry_run=True)
    arms["later_reader_dry_run_HO"] = {"rr": lr["rule"]["rr"], "equals_primary_HO": bool(abs(lr["rule"]["rr"] - R["HO"]["rr"]) < 1e-12),
                                       "verdict": lr["verdict"], "thr": lr["thr"]}
    arms["per_event_ratio_IS"] = R["IS"]["per_event_ratio"]
    arms["per_event_ratio_HO"] = R["HO"]["per_event_ratio"]
    out["arms"] = arms
    return out


def etf(thr: dict) -> dict:
    out: dict = {}
    pp = DE.etf_pairs()["pairs"]
    R = {}
    for e in ("E1", "E2", "GAP", "HO"):
        q = DE.by_seg(pp, e)
        R[e] = _cal_ratio(ST.ratio_rule(q, C.Q_H0, None, C.N_BOOT, C.SEED + 11), q, ("ETF", e), C.Q_H0, C.Q_H0, C.Q_H0, thr[e])
    a_pass, a_fail = ST.eras_is({e: R[e] for e in ("E1", "E2")})
    va, vb = ST.two_part(a_pass, a_fail, R["HO"]["pass"], R["HO"]["fail"])
    out["primary"] = R
    out["verdict"] = {"llm_in_sample": va, "clean_holdout": vb}
    arms: dict = {}
    for v in ("oc_raw", "c2c", "next"):
        q = DE.etf_pairs(value=v)["pairs"]
        arms[v] = {e: _slim(ST.ratio_rule(DE.by_seg(q, e), C.Q_H0, None, 2000, C.SEED + 12, False)) for e in ("E1", "E2", "GAP", "HO")}
    q = DE.etf_pairs(syms=C.ETF_ARM)["pairs"]
    arms["TLT"] = {e: _slim(ST.ratio_rule(DE.by_seg(q, e), C.Q_H0, None, 2000, C.SEED + 13, False)) for e in ("E1", "E2", "GAP", "HO")}
    for s in C.ETFS:
        q = [p for p in pp if p["inst"] == s]
        arms[f"only_{s}"] = {e: _slim(ST.ratio_rule(DE.by_seg(q, e), C.Q_H0, None, 2000, C.SEED + 14, False)) for e in ("E1", "E2", "GAP", "HO")}
    out["arms"] = arms
    return out


def iev(thr: dict) -> dict:
    from .premise import REPS_CAL

    out: dict = {}
    ev = {c: DE.iev_events(c)["events"] for c in C.COINS}

    def rule_of(evs: list[dict], seed: int, key: str = "lev", nb: int = C.N_BOOT) -> dict:
        r = ST.mean_rule([x[key] for x in evs], nb, seed)
        r["events"] = {str(x["event"]): x[key] for x in evs}
        return r

    R = {}
    for e in ("E1", "E2", "HO"):
        q = [x for x in ev["BTC"] if x["seg"] == e]
        r = rule_of(q, C.SEED + 21)
        d0 = ST.pseudo_mean(q, 0.0, REPS_CAL, SEEDS[("IEV", e)])
        t = ST.thresholds(d0, ST.pseudo_mean(q, 0.0, REPS_CAL, SEEDS[("IEV", e)] + 1))
        r["boot_pass"], r["boot_fail"] = r.pop("pass"), r.pop("fail")
        r["thr"] = t
        r["thr_equals_premise"] = bool(abs(t["pass_q95"] - thr[e]["pass_q95"]) < 1e-12 and abs(t["fail_q05"] - thr[e]["fail_q05"]) < 1e-12)
        r["pass"], r["fail"] = ST.cal_flags(r["mean"], t, 0.0)
        r["p_cal"] = float((1 + np.sum(d0 >= r["mean"])) / (len(d0) + 1)) if r["mean"] is not None else 1.0
        R[e] = r
    a_pass, a_fail = ST.eras_is({e: R[e] for e in ("E1", "E2")})
    va, vb = ST.two_part(a_pass, a_fail, R["HO"]["pass"], R["HO"]["fail"])
    out["primary"] = R
    out["verdict"] = {"llm_in_sample": va, "clean_holdout": vb}
    arms: dict = {"BTC_2020_2021": rule_of([x for x in ev["BTC"] if x["seg"] == "A2020"], C.SEED + 22, nb=2000)}
    arms["ETH"] = {e: rule_of([x for x in ev["ETH"] if x["seg"] == e], C.SEED + 23, nb=2000) for e in ("E2", "HO")}
    arms["iev_O6F_metric_BTC"] = {e: rule_of([x for x in ev["BTC"] if x["seg"] == e], C.SEED + 24, "iev", 2000) for e in ("E1", "E2", "HO", "A2020")}
    pooled: dict = {}
    for c in C.COINS:
        for x in ev[c]:
            pooled.setdefault(x["event"], []).append(x["lev"])
    arms["pooled_coins"] = {e: rule_of([{"event": d, "lev": float(np.mean(v))} for d, v in sorted(pooled.items()) if C.era_iev(d) == e],
                                       C.SEED + 25, nb=2000) for e in ("E1", "E2", "HO")}
    arms["nfp"] = "no NFP day in O6F's rows (FOMC-matched days are Wednesdays or Thursdays; NFP is a Friday): not computable without the option history"
    out["arms"] = arms
    return out


def stats() -> dict:
    pr = C.gate()
    thr = pr["thresholds"]
    res = {"premise_power": pr["power"], "REP-D2FOMC-ES": es(thr["REP-D2FOMC-ES"]), "MEC-FOMCDAY-ETF": etf(thr["MEC-FOMCDAY-ETF"]),
           "REP-IEV-CPI": iev(thr["REP-IEV-CPI"])}
    p = {"REP-D2FOMC-ES": res["REP-D2FOMC-ES"]["primary"]["IS"]["p_cal"],
         "MEC-FOMCDAY-ETF": max(res["MEC-FOMCDAY-ETF"]["primary"][e]["p_cal"] for e in ("E1", "E2")),
         "REP-IEV-CPI": max(res["REP-IEV-CPI"]["primary"][e]["p_cal"] for e in ("E1", "E2"))}
    res["holm_IS"] = {"p": p, "holm": C.holm(p)}
    n = {"FORECAST": C.n_trials("FORECAST"), "OPTIONS": C.n_trials("OPTIONS"), "PROGRAM": C.n_trials("PROGRAM")}
    res["n_trials"] = n
    res["sidak_IS"] = {"REP-D2FOMC-ES": {"FORECAST": C.sidak(p["REP-D2FOMC-ES"], n["FORECAST"]), "PROGRAM": C.sidak(p["REP-D2FOMC-ES"], n["PROGRAM"])},
                       "MEC-FOMCDAY-ETF": {"FORECAST": C.sidak(p["MEC-FOMCDAY-ETF"], n["FORECAST"]), "PROGRAM": C.sidak(p["MEC-FOMCDAY-ETF"], n["PROGRAM"])},
                       "REP-IEV-CPI": {"OPTIONS": C.sidak(p["REP-IEV-CPI"], n["OPTIONS"]), "PROGRAM": C.sidak(p["REP-IEV-CPI"], n["PROGRAM"])}}
    res["thr_equals_premise_all"] = all(res[k]["primary"][s]["thr_equals_premise"] for k in ("REP-D2FOMC-ES", "MEC-FOMCDAY-ETF", "REP-IEV-CPI")
                                        for s in res[k]["primary"])
    C.save("res_fomcx.json", res)
    for k in ("REP-D2FOMC-ES", "MEC-FOMCDAY-ETF", "REP-IEV-CPI"):
        C.log(k, res[k]["verdict"])
    return res


if __name__ == "__main__":
    for s in sys.argv[1:] or ["stats"]:
        {"stats": stats}[s]()
