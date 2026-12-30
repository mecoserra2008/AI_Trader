"""D2FINE statistics and placebo machinery (frozen at the premise commit; unit-tested).

Pairs, matching, winsorising and the ratio of sums are RELGAP's (relgap.data.pairs_matrix / anchors_for / trailing_median,
frozen at d2b4aa8) on one unit (BTCUSDT): a meeting counts when its window value is valid, D2GATE's 8 baseline dates
(previous same-weekday days without any calendar event) are on the grid with >= 4 valid values and the trailing median is
finite; every value of the pair is capped at 50 x the median of that window's value over the 56 grid days before the meeting
(FOMC dates left out). No warm-up (the 5m file's start is not a listing). RR_W = sum_e N_e / sum_e D_e.

Registered decision (the placebo-calibrated reading of the ideation's lb90 / ub90; amended in the premise, see premise.py):
    A clause  lb90(RR_A) > 1.2   <=>  RR_A > 1.2 and p_A = (1 + #{ref_A(1.2) >= RR_A}) / (n + 1) < 0.05
    B clause  ub90(RR_B) < 1.5   <=>  RR_B < 1.5 and q_B = (1 + #{ref_B(1.5) <= RR_B}) / (n + 1) < 0.05
    supports iff both; contradicts iff lb90(RR_B) > 1.5  <=>  RR_B > 1.5 and p_B = (1 + #{ref_B(1.5) >= RR_B}) / (n + 1) < 0.05
ref_W(c): the RR_W of placebo draws (every meeting replaced by a random event-free Tuesday .. Friday of its calendar month,
relgap.placebo.pool / anchors, with its own 8 matched days) whose placebo-day window value is multiplied by c before the cap.
A and B use the SAME placebo days in each draw (their dependence is kept). Companion: the meeting-cluster percentile bootstrap
(5 / 95 %) of RR_A and RR_B on the same resamples.
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.relgap import data as RDA
from ai_trader.research.relgap import placebo as RPL
from ai_trader.research.relgap import stats as RST

from . import common as C


def med_for(X: np.ndarray, days: list[str], fomc_days: set[str]) -> np.ndarray:
    excl = np.array([d in fomc_days for d in days])
    return RDA.trailing_median(X, excl, C.MED_WINDOW, C.MED_MIN)


def totals(X: np.ndarray, pos: dict, anchors: list, med: np.ndarray | None, mult: float = 1.0, cap: bool = True) -> dict:
    pm = RDA.pairs_matrix(X, pos, anchors, None, None, med if cap else None, C.CAP_K if cap else None, mult=mult)
    pm["era"] = [C.era_of(a[0]) for a in anchors]
    return pm


def rr_sel(pm: dict, eras: tuple[str, ...] | None = None, min_rel: int = 1) -> float | None:
    sel = pm["D"] > 0
    if eras is not None:
        sel = sel & np.array([e in eras for e in pm["era"]], bool)
    if sel.sum() < min_rel:
        return None
    return float(pm["N"][sel].sum() / pm["D"][sel].sum())


def p_high(x: float | None, ref: np.ndarray) -> float | None:
    r = C.finite(ref)
    if x is None or not np.isfinite(x) or len(r) == 0:
        return None
    return float((1 + np.sum(r >= x)) / (len(r) + 1))


def p_low(x: float | None, ref: np.ndarray) -> float | None:
    r = C.finite(ref)
    if x is None or not np.isfinite(x) or len(r) == 0:
        return None
    return float((1 + np.sum(r <= x)) / (len(r) + 1))


def decide(rr_a: float | None, rr_b: float | None, ref_a12: np.ndarray, ref_b15: np.ndarray) -> dict:
    pa = p_high(rr_a, ref_a12)
    qb = p_low(rr_b, ref_b15)
    pb = p_high(rr_b, ref_b15)
    a_ok = bool(rr_a is not None and rr_a > C.A_H0 and pa is not None and pa < C.ALPHA)
    b_ok = bool(rr_b is not None and rr_b < C.B_H and qb is not None and qb < C.ALPHA)
    fail = bool(rr_b is not None and rr_b > C.B_H and pb is not None and pb < C.ALPHA)
    ok = a_ok and b_ok
    r_a, r_b = C.finite(ref_a12), C.finite(ref_b15)
    return {"rr_a": rr_a, "rr_b": rr_b, "p_a_at_1.2": pa, "q_b_low_at_1.5": qb, "p_b_high_at_1.5": pb, "a_clause": a_ok, "b_clause": b_ok,
            "lb90_equiv_a_threshold": float(np.quantile(r_a, 0.95)) if len(r_a) else None,
            "ub90_equiv_b_threshold": float(np.quantile(r_b, 0.05)) if len(r_b) else None,
            "contradict_threshold_b": float(np.quantile(r_b, 0.95)) if len(r_b) else None,
            "n_ref": [int(len(r_a)), int(len(r_b))], "pass": ok, "fail": fail,
            "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def boot(pmA: dict, pmB: dict, sel: np.ndarray, n_boot: int, seed: int) -> dict:
    """Meeting-cluster percentile bootstrap (5 / 95 %) of RR_A and RR_B on the same resamples."""
    k = sel & (pmA["D"] > 0) & (pmB["D"] > 0)
    nA, dA, nB, dB = pmA["N"][k], pmA["D"][k], pmB["N"][k], pmB["D"][k]
    m = len(nA)
    if m < 2:
        return {"meetings": int(m)}
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, m))
    for i in range(n_boot):
        W[i] = np.bincount(rng.integers(0, m, m), minlength=m)
    with np.errstate(divide="ignore", invalid="ignore"):
        ba = (W @ nA) / (W @ dA)
        bb = (W @ nB) / (W @ dB)
    ba, bb = np.where(np.isfinite(ba), ba, np.inf), np.where(np.isfinite(bb), bb, np.inf)
    lb_a, ub_a = float(np.quantile(ba, 0.05)), float(np.quantile(ba, 0.95))
    lb_b, ub_b = float(np.quantile(bb, 0.05)), float(np.quantile(bb, 0.95))
    return {"meetings": int(m), "rr_a": float(nA.sum() / dA.sum()), "rr_b": float(nB.sum() / dB.sum()), "lb90_a": lb_a, "ub90_a": ub_a,
            "lb90_b": lb_b, "ub90_b": ub_b, "boot_pass": bool(lb_a > C.A_H0 and ub_b < C.B_H), "boot_fail": bool(lb_b > C.B_H)}


def pool_for(P: dict, fomc_days: set[str], excl_days: set[str], evd: set[int], windows=("A", "B")) -> dict:
    ok = np.ones(len(P["days"]), bool)
    for w in windows:
        x = P["X"][w]["RV"]
        ok &= np.isfinite(x) & (x >= 0)
    days_ok = [d for d, k in zip(P["days"], ok, strict=True) if k]
    return RPL.pool(days_ok, fomc_days | excl_days, evd, nyse_only=False)


def placebo(XA: np.ndarray, XB: np.ndarray, pos: dict, an: list, pool: dict, evd: set[int], medA, medB, effects_a: tuple, effects_b: tuple,
            n_rep: int, seed: int, min_rel: int, eras: tuple[str, ...] | None = None) -> dict:
    """Per draw: pooled RR_A at each c in effects_a and RR_B at each c in effects_b (same placebo days), plus era RRs at c=1
    and at the boundaries (for the era-level descriptive p). Draws with fewer than min_rel placebo meetings carrying a pair are
    NaN."""
    rng = np.random.default_rng(seed)
    A = {c: np.full(n_rep, np.nan) for c in effects_a}
    B = {c: np.full(n_rep, np.nan) for c in effects_b}
    eraA = {e: np.full(n_rep, np.nan) for e in C.SEGS}
    eraB = {e: np.full(n_rep, np.nan) for e in C.SEGS}
    tot = []
    for i in range(n_rep):
        pa = RPL.anchors(an, pool, evd, rng)
        keepA = keepB = None
        for c in effects_a:
            pm = totals(XA, pos, pa, medA, mult=c)
            if c == effects_a[0]:
                keepA = pm
            v = rr_sel(pm, eras, min_rel)
            A[c][i] = v if v is not None else np.nan
            if c == C.A_H0:
                for e in C.SEGS:
                    ve = rr_sel(pm, (e,), 1)
                    eraA[e][i] = ve if ve is not None else np.nan
        for c in effects_b:
            pm = totals(XB, pos, pa, medB, mult=c)
            if c == effects_b[0]:
                keepB = pm
            v = rr_sel(pm, eras, min_rel)
            B[c][i] = v if v is not None else np.nan
            if c == C.B_H:
                for e in C.SEGS:
                    ve = rr_sel(pm, (e,), 1)
                    eraB[e][i] = ve if ve is not None else np.nan
        tot.append((keepA, keepB))
    return {"A": A, "B": B, "eraA": eraA, "eraB": eraB, "totals": tot}


def rule_rates(sim: dict, n_ref: int, scenarios: list[tuple[float, float]]) -> dict:
    """Draws [0, n_ref) give ref_A(1.2) and ref_B(1.5); draws [n_ref, end) with (cA, cB) injected are tested with decide()."""
    ref_a = sim["A"][C.A_H0][:n_ref]
    ref_b = sim["B"][C.B_H][:n_ref]
    out = {}
    for ca, cb in scenarios:
        va, vb = sim["A"][ca][n_ref:], sim["B"][cb][n_ref:]
        res = [decide(float(x), float(y), ref_a, ref_b) for x, y in zip(va, vb, strict=True) if np.isfinite(x) and np.isfinite(y)]
        out[f"{ca}/{cb}"] = {"pass": float(np.mean([r["pass"] for r in res])) if res else None,
                             "fail": float(np.mean([r["fail"] for r in res])) if res else None,
                             "a_clause": float(np.mean([r["a_clause"] for r in res])) if res else None,
                             "b_clause": float(np.mean([r["b_clause"] for r in res])) if res else None,
                             "median_rr_a": float(np.median(C.finite(va))) if len(C.finite(va)) else None,
                             "median_rr_b": float(np.median(C.finite(vb))) if len(C.finite(vb)) else None, "n": len(res)}
    return out


def boot_rule_rates(XA, XB, pos, an, pool, evd, medA, medB, scenarios, n: int, seed: int, n_boot: int = 1000) -> dict:
    """The ideation's literal percentile-bootstrap rule (lb90_A > 1.2 and ub90_B < 1.5 passes; lb90_B > 1.5 contradicts) on
    n placebo draws per scenario (cA, cB)."""
    out = {}
    for j, (ca, cb) in enumerate(scenarios):
        rng = np.random.default_rng(seed + j)
        ps = fs = k = 0
        for i in range(n):
            pa = RPL.anchors(an, pool, evd, rng)
            pmA = totals(XA, pos, pa, medA, mult=ca)
            pmB = totals(XB, pos, pa, medB, mult=cb)
            b = boot(pmA, pmB, np.ones(len(pa), bool), n_boot, seed + 1000 * j + i)
            if "boot_pass" not in b:
                continue
            ps += b["boot_pass"]
            fs += b["boot_fail"]
            k += 1
        out[f"{ca}/{cb}"] = {"pass": ps / max(k, 1), "fail": fs / max(k, 1), "n": k}
    return out


def qmle(N: np.ndarray, D: np.ndarray, h0: float) -> dict:
    """Poisson QMLE with offset: exp(b) = sum N / sum D; CR1 meeting-clustered SE of b; one-sided p of b <= ln h0."""
    import math

    N, D = np.asarray(N, float), np.asarray(D, float)
    k = D > 0
    N, D = N[k], D[k]
    G = len(N)
    if G < 2 or D.sum() <= 0 or N.sum() <= 0:
        return {"rr": None, "se_log": None, "z": None, "clusters": int(G)}
    rr = N.sum() / D.sum()
    s = N - rr * D
    se = math.sqrt(G / (G - 1) * np.sum(s ** 2)) / (rr * D.sum())
    return {"rr": float(rr), "se_log": float(se), "z": float((math.log(rr) - math.log(h0)) / se) if se > 0 else None, "clusters": int(G)}


def calib(rr: float | None, ref: np.ndarray, h1: float) -> dict:
    return RST.calib_rule(rr, ref, rr is not None and rr >= h1)
