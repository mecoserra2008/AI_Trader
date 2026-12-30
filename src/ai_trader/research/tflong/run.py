"""TFLONG run (block TFLONG in research/hypotheses.yaml; code frozen at the premise commit). RB-1: refuses to start unless
data/research/tflong/premise.json has all_pass.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name tflong --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflong.run [ongap wkgap tfwin dtfwin dwknd]

REP-ONGAP-ETF: llm_in_sample supports iff era A (2000-01-03 .. 2012-12-31) and era B (2013-01-02 .. 2025-06-30) both pass
(stats.g_test), contradicts iff either fails, else inconclusive; decisive p = the larger era p. clean_holdout = the rule on
2026-07-01 .. 12-21. MEC-WKGAP-ETF: the same two-era rule with stats.m_test; clean_holdout = the rule on the holdout (reported;
26 weeks). OSA-TFWIN-FACT: clean_holdout = the futures arm's maxmin rule with the winsum allowance (the ETF arm is reported:
premise design change). D-TFWIN-HIT and D-WKND-OPT: descriptive tables.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST


def _slim(r: dict) -> dict:
    return {k: r.get(k) for k in ("G", "M", "lb95", "ub95", "p", "p_an", "se_an_log", "days", "weeks", "n_num", "n_den", "verdict", "pass", "fail")}


def _point(M: dict, mask: np.ndarray | None = None, hours: bool = False) -> float | None:
    A, B = M["A"], M["B"]
    if mask is not None:
        A, B = A[mask], B[mask]
    if hours:
        Hh = M["H"] if mask is None else M["H"][mask]
        return float(A.sum() / (B.sum() / Hh.sum()) * (1.0 / (M["N"] if mask is None else M["N"][mask]).sum())) if B.sum() > 0 else None
    return float(C.CASH_HOURS * A.sum() / B.sum()) if B.sum() > 0 else None


def allowance(G: float | None) -> dict:
    """sqrt(1 + G / (k^2 H)): the stop-distance factor that absorbs a gap of G cash hours on a k-sigma, H-hour stop."""
    if G is None:
        return {}
    return {f"k{k}_H{H}": math.sqrt(1 + G / (k * k * H)) for k in (2, 3, 4) for H in (1, 4, 24)}


# ===================================================================================================== REP-ONGAP-ETF
def ongap() -> dict:
    tabs = DA.equity_tables()
    segs = {**C.ERAS, "HO": C.HO}
    out = {"segments": {}, "arms": {}}
    for i, (e, (lo, hi)) in enumerate(segs.items()):
        M = DA.day_matrix(tabs, lo, hi)
        r = ST.g_test(M["A"], M["B"], seed=C.SEED + 10 * i)
        r["etf_days"] = float(M["N"].sum())
        r["per_etf"] = {s: {"G": float(C.CASH_HOURS * M["A"][:, j].sum() / M["B"][:, j].sum()), "days": int(M["N"][:, j].sum())} for j, s in enumerate(M["syms"])}
        r["G_hours_weighted"] = _point(M, hours=True)
        mon, ph = M["kind"] == "monday", M["kind"] == "post_holiday"
        r["G_mondays"], r["G_post_holiday"], r["G_tue_fri"] = _point(M, mon), _point(M, ph), _point(M, ~mon & ~ph)
        r["allowance"] = allowance(r.get("G"))
        r["window"] = [lo, hi]
        out["segments"][e] = r
        C.log("ongap", e, r.get("G"), r.get("lb95"), r.get("p"), r["verdict"])
    vA, vB = out["segments"]["A"]["verdict"], out["segments"]["B"]["verdict"]
    v = "supports" if (vA == "supports" and vB == "supports") else ("contradicts" if "contradicts" in (vA, vB) else "inconclusive")
    ps = [out["segments"][e]["p"] for e in C.ERAS]
    pa = [out["segments"][e]["p_an"] for e in C.ERAS]
    out["llm_in_sample"] = {"verdict": v, "decisive_p": max(ps) if all(p is not None for p in ps) else None,
                            "decisive_p_analytic": max(pa) if all(p is not None for p in pa) else None}
    out["clean_holdout"] = {"verdict": out["segments"]["HO"]["verdict"], "p": out["segments"]["HO"]["p"]}
    # ---- arms (reported, no verdict weight)
    arms = out["arms"]
    for nm, kw in (("keep_stale", {"keep_stale": True}),):
        t2 = DA.equity_tables(**kw)
        arms[nm] = {e: _slim(ST.g_test(*(lambda M: (M["A"], M["B"]))(DA.day_matrix(t2, lo, hi)), n_boot=500, seed=C.SEED + 100)) for e, (lo, hi) in segs.items()}
    arms["ex_early_closes"] = {e: _slim(ST.g_test(*(lambda M: (M["A"], M["B"]))(DA.day_matrix(tabs, lo, hi, exclude_early=True)), n_boot=500, seed=C.SEED + 101))
                               for e, (lo, hi) in segs.items()}
    M = DA.day_matrix(tabs, *C.GAP_ARM)
    arms["rows_2025H2_2026H1"] = _slim(ST.g_test(M["A"], M["B"], n_boot=500, seed=C.SEED + 102))
    noneq = {s: DA.used(DA.rows(s)) for s in C.NONEQ_ETFS}
    arms["non_equity"] = {}
    for e, (lo, hi) in segs.items():
        M = DA.day_matrix(noneq, lo, hi)
        r = _slim(ST.g_test(M["A"], M["B"], n_boot=500, seed=C.SEED + 103)) if len(M["days"]) >= C.MIN_DAYS_SEG else {"days": len(M["days"])}
        r["per_etf"] = {s: (float(C.CASH_HOURS * M["A"][:, j].sum() / M["B"][:, j].sum()) if M["B"][:, j].sum() > 0 else None) for j, s in enumerate(M["syms"])}
        arms["non_equity"][e] = r
    idx = {s: DA.used(DA.rows(s, "index")) for s in C.INDEX_ARM}
    arms["index_opens_from_2013"] = {}
    for e, (lo, hi) in (("B_from_2013", (C.INDEX_FROM, C.ERAS["B"][1])), ("HO", C.HO)):
        M = DA.day_matrix(idx, lo, hi)
        r = _slim(ST.g_test(M["A"], M["B"], n_boot=500, seed=C.SEED + 104))
        r["per_index"] = {s: float(C.CASH_HOURS * M["A"][:, j].sum() / M["B"][:, j].sum()) for j, s in enumerate(M["syms"])}
        arms["index_opens_from_2013"][e] = r
    raw = {s: DA.used(DA.rows(s, "ext_raw")) for s in ("IVV", "QQQ")}
    adj = {s: tabs[s] for s in ("IVV", "QQQ")}
    arms["raw_vs_adjusted_IVV_QQQ"] = {e: {"G_raw": _point(DA.day_matrix(raw, lo, hi)), "G_adjusted": _point(DA.day_matrix(adj, lo, hi))} for e, (lo, hi) in segs.items()}
    C.save("res_ongap.json", out)
    return out


# ===================================================================================================== MEC-WKGAP-ETF
def wkgap() -> dict:
    tabs = DA.equity_tables()
    segs = {**C.ERAS, "HO": C.HO}
    out = {"segments": {}, "arms": {}}
    for i, (e, (lo, hi)) in enumerate(segs.items()):
        M = DA.day_matrix(tabs, lo, hi)
        T = ST.week_totals(M["A"], M["N"], M["kind"], M["week"])
        r = ST.m_test(T, seed=C.SEED + 30 + 10 * i, min_num=(C.MIN_MONDAYS * len(C.EQUITY_ETFS)) if e in C.ERAS else 1)
        Th = ST.week_totals(M["A"], M["N"], M["kind"], M["week"], num_kind="post_holiday")
        r["M_post_holiday"] = ST.m_point(Th) if Th["Nn"].sum() > 0 else None
        r["post_holiday_rows"] = float(Th["Nn"].sum())
        per = {}
        for j, s in enumerate(M["syms"]):
            Ts = ST.week_totals(M["A"][:, [j]], M["N"][:, [j]], M["kind"], M["week"])
            per[s] = ST.m_point(Ts) if Ts["Nn"].sum() > 0 and Ts["Nd"].sum() > 0 else None
        r["per_etf"] = per
        r["window"] = [lo, hi]
        out["segments"][e] = r
        C.log("wkgap", e, r.get("M"), r.get("lb95"), r.get("p"), r["verdict"])
    vA, vB = out["segments"]["A"]["verdict"], out["segments"]["B"]["verdict"]
    v = "supports" if (vA == "supports" and vB == "supports") else ("contradicts" if "contradicts" in (vA, vB) else "inconclusive")
    ps = [out["segments"][e]["p"] for e in C.ERAS]
    pa = [out["segments"][e]["p_an"] for e in C.ERAS]
    out["llm_in_sample"] = {"verdict": v, "decisive_p": max(ps) if all(p is not None for p in ps) else None,
                            "decisive_p_analytic": max(pa) if all(p is not None for p in pa) else None}
    out["clean_holdout"] = {"verdict": out["segments"]["HO"]["verdict"], "p": out["segments"]["HO"]["p"]}
    M = DA.day_matrix(tabs, *C.GAP_ARM)
    T = ST.week_totals(M["A"], M["N"], M["kind"], M["week"])
    out["arms"]["rows_2025H2_2026H1"] = {"M": ST.m_point(T), "mondays": float(T["Nn"].sum())}
    C.save("res_wkgap.json", out)
    return out


# ===================================================================================================== OSA-TFWIN-FACT
def tfwin() -> dict:
    from . import stops as SP

    fp = {s: SP.fut_panel(s) for s in SP.FUT}
    eg = {s: SP.etf_grid(s) for s in SP.ETF_ALL}
    fac = SP.factors(fp)
    out = {"factors": fac}
    out["HO_winsum"] = SP.tfwin(fp, eg, fac, "HO", "winsum", seed=C.SEED + 50)
    out["verdict"] = out["HO_winsum"]["futures"]["verdict"]
    for seg in ("IS", "HO"):
        for opt in ("none", "cash2", "winsum"):
            if seg == "HO" and opt == "winsum":
                continue
            out[f"{seg}_{opt}"] = SP.tfwin(fp, eg, fac, seg, opt, n_boot=500, seed=C.SEED + 51)
    C.save("res_tfwin.json", out)
    C.log("tfwin", out["verdict"], out["HO_winsum"]["futures"].get("ratio"), out["HO_winsum"]["etf"].get("ratio"))
    return out


# ===================================================================================================== D-TFWIN-HIT
def dtfwin() -> dict:
    from . import stops as SP

    fp = {s: SP.fut_panel(s) for s in SP.FUT}
    eg = {s: SP.etf_grid(s) for s in SP.ETF_ALL}
    fac = SP.factors(fp)
    out = {"factors": fac, "cells": SP.hit_tables(fp, eg, fac)}
    C.save("res_dtfwin.json", out)
    return out


# ===================================================================================================== D-WKND-OPT
def dwknd() -> dict:
    from ai_trader.research.wkcarry import common as WC

    from . import stops as SP

    fp = {s: SP.fut_panel(s) for s in SP.FUT}
    out = {"es_nq_1h_exact": {"IS_2024-08_2026-06": SP.wknd_exact(fp, "2024-08-01", "2026-07-01"), "HO_2026-07_12": SP.wknd_exact(fp, "2026-07-01", "2026-12-23")},
           "daily": {}}
    for grp, codes in (("commodity", WC.PRIMARY_MARKETS), ("equity_index", WC.ARMS["equity_index"])):
        out["daily"][grp] = {e: SP.wknd_daily(codes, lo, hi) for e, (lo, hi) in WC.ERAS.items()}
        C.log("dwknd", grp, {e: v.get("weekends") for e, v in out["daily"][grp].items()})
    C.save("res_dwknd.json", out)
    return out


RUN = {"ongap": ongap, "wkgap": wkgap, "tfwin": tfwin, "dtfwin": dtfwin, "dwknd": dwknd}

if __name__ == "__main__":
    C.gate()
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        RUN[name]()
        C.log(name, "done", f"{time.time() - t0:.0f}s")
    _ = pl
