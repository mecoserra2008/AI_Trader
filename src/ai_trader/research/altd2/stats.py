"""ALTD2 statistics and placebo machinery (frozen at the premise commit; unit-tested).

Pairs, matching, winsorising and the ratio of sums are RELGAP's (relgap.data.pairs_matrix / anchors_for / trailing_median,
frozen at d2b4aa8), as in D2FINE, on the basket's segment columns: a meeting counts when its column's window value is valid,
D2GATE's 8 baseline dates (previous same-weekday days without any calendar event) are on the grid with >= 4 valid values and
the trailing median is finite; every value of the pair is capped at 50 x the median of that column's window value over the 56
grid days before the meeting (FOMC dates left out). RR_W = sum_e N_e / sum_e D_e.

Registered decision (the ideation's rule in its placebo-calibrated form; see premise.py for the checks):
    supports     RR_B > 1.2 and p = (1 + #{ref(1.2) >= RR_B}) / (n + 1) < 0.05, pooled llm_in_sample,
                 and no IS era with RR_B,e below its placebo q05 at 1.2: q_e = (1 + #{ref_e(1.2) <= RR_B,e}) / (n + 1) >= 0.05
    contradicts  RR_B < 1.2 and q = (1 + #{ref(1.2) <= RR_B}) / (n + 1) < 0.05 (the alt excess is over by +90)
    inconclusive otherwise, or with fewer than 30 IS meetings carrying a pair
ref(c): the pooled IS RR_B of placebo draws (every meeting replaced by a random event-free Tuesday .. Friday of its calendar
month, relgap.placebo.pool / anchors, with its own 8 matched days and its segment's column) whose placebo-day value is
multiplied by c before the cap; ref_e(c) the same draws restricted to era e.
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.relgap import data as RDA
from ai_trader.research.relgap import placebo as RPL

from . import common as C


def med_for(X: np.ndarray, days: list[str], fomc_days: set[str]) -> np.ndarray:
    excl = np.array([d in fomc_days for d in days])
    return RDA.trailing_median(X, excl, C.MED_WINDOW, C.MED_MIN)


def seg_col_ok(anchors: list, ncols: int = len(C.COLS)) -> np.ndarray:
    """E x ncols: True only in the column of the anchor's own segment (C.COLS order)."""
    uo = np.zeros((len(anchors), ncols), bool)
    for e, a in enumerate(anchors):
        s = C.era_of(a[0])
        if s in C.COLS:
            uo[e, C.COLS.index(s)] = True
    return uo


def members_ok(mem: dict[str, list[int]], units: list[int]):
    """unit_ok factory for the coin panel: a coin counts for an anchor iff it is a member of the anchor segment's basket."""
    pos = {u: j for j, u in enumerate(units)}

    def f(anchors: list) -> np.ndarray:
        uo = np.zeros((len(anchors), len(units)), bool)
        for e, a in enumerate(anchors):
            for u in mem.get(C.era_of(a[0]), []):
                if u in pos:
                    uo[e, pos[u]] = True
        return uo
    return f


def totals(X: np.ndarray, pos: dict, anchors: list, med: np.ndarray | None, uo_fn=seg_col_ok, mult: float = 1.0, cap: bool = True) -> dict:
    uo = uo_fn(anchors) if uo_fn is not None else None
    pm = RDA.pairs_matrix(X, pos, anchors, uo, None, med if cap else None, C.CAP_K if cap else None, mult=mult)
    pm["era"] = [C.era_of(a[0]) for a in anchors]
    return pm


def rr_sel(pm: dict, eras: tuple[str, ...] | None = None, min_rel: int = 1, keep: np.ndarray | None = None) -> float | None:
    sel = pm["D"] > 0
    if eras is not None:
        sel = sel & np.array([e in eras for e in pm["era"]], bool)
    if keep is not None:
        sel = sel & keep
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


def decide(rr: float | None, ref: np.ndarray, era_rr: dict | None = None, era_ref: dict | None = None, n_rel: int | None = None,
           min_rel: int = C.MIN_REL_IS) -> dict:
    """The registered rule (module docstring). era_rr / era_ref None -> no era clause (holdout, later read)."""
    p = p_high(rr, ref)
    q = p_low(rr, ref)
    era_q = {e: p_low(era_rr.get(e), era_ref[e]) for e in era_rr} if era_rr is not None and era_ref is not None else {}
    era_ok = all(v is None or v >= C.ALPHA for v in era_q.values())
    enough = n_rel is None or n_rel >= min_rel
    ok = bool(enough and rr is not None and rr > C.H0 and p is not None and p < C.ALPHA and era_ok)
    fail = bool(enough and rr is not None and rr < C.H0 and q is not None and q < C.ALPHA)
    r = C.finite(ref)
    return {"rr": rr, "p_high_at_1.2": p, "q_low_at_1.2": q, "era_q_low_at_1.2": era_q, "era_clause": era_ok, "n_rel": n_rel,
            "pass_threshold": float(np.quantile(r, 0.95)) if len(r) else None,
            "contradict_threshold": float(np.quantile(r, 0.05)) if len(r) else None, "n_ref": int(len(r)),
            "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def pool_for(X: np.ndarray, days: list[str], T: np.ndarray, exclude: set[str], evd: set[int]) -> dict:
    """Placebo pool: grid days whose own segment column carries a valid value (Tuesday .. Friday, event-free, same month)."""
    ok = []
    for i, d in enumerate(days):
        s = C.era_of(int(T[i]))
        if s in C.COLS:
            v = X[i, C.COLS.index(s)]
            if np.isfinite(v) and v >= 0:
                ok.append(d)
    return RPL.pool(ok, exclude, evd, nyse_only=False)


def placebo(X: np.ndarray, pos: dict, an: list, pool: dict, evd: set[int], med: np.ndarray, effects: tuple, n_rep: int, seed: int,
            min_rel: int, eras: tuple[str, ...] | None = C.IS_ERAS, uo_fn=seg_col_ok, era_effects: tuple = (C.H0,)) -> dict:
    """Per draw: pooled RR at each c (over `eras`; None -> every anchor) and per-segment RR at each c in era_effects.
    Draws with fewer than min_rel placebo meetings carrying a pair are NaN."""
    rng = np.random.default_rng(seed)
    out = {c: np.full(n_rep, np.nan) for c in effects}
    era = {c: {e: np.full(n_rep, np.nan) for e in C.SEGS} for c in era_effects}
    for i in range(n_rep):
        pa = RPL.anchors(an, pool, evd, rng)
        for c in effects:
            pm = totals(X, pos, pa, med, uo_fn, mult=c)
            v = rr_sel(pm, eras, min_rel)
            out[c][i] = v if v is not None else np.nan
            if c in era_effects:
                for e in C.SEGS:
                    ve = rr_sel(pm, (e,), 1)
                    era[c][e][i] = ve if ve is not None else np.nan
    return {"rr": out, "era": era}


def rule_rates(sim: dict, n_ref: int, effects: tuple, era_clause: bool = True, min_rel: int | None = None) -> dict:
    """Draws [0, n_ref) give ref(1.2) (pooled and per era); draws [n_ref, end) with c injected are tested with decide()."""
    ref = sim["rr"][C.H0][:n_ref]
    era_ref = {e: v[:n_ref] for e, v in sim["era"][C.H0].items()} if era_clause else None
    out = {}
    for c in effects:
        va = sim["rr"][c][n_ref:]
        res, res0 = [], []
        for j, x in enumerate(va):
            if not np.isfinite(x):
                continue
            er = {e: (float(sim["era"][c][e][n_ref + j]) if c in sim["era"] and np.isfinite(sim["era"][c][e][n_ref + j]) else None)
                  for e in C.IS_ERAS} if era_clause and c in sim["era"] else None
            res.append(decide(float(x), ref, er, era_ref))
            res0.append(decide(float(x), ref))
        out[str(c)] = {"pass": float(np.mean([r["pass"] for r in res])) if res else None,
                       "pass_no_era_clause": float(np.mean([r["pass"] for r in res0])) if res0 else None,
                       "fail": float(np.mean([r["fail"] for r in res])) if res else None,
                       "era_clause_fails": float(np.mean([not r["era_clause"] for r in res])) if res else None,
                       "median_rr": float(np.median(C.finite(va))) if len(C.finite(va)) else None, "n": len(res)}
    return out


def boot(pm: dict, sel: np.ndarray, n_boot: int, seed: int) -> dict:
    """Meeting-cluster percentile bootstrap (5 / 95 %) of the pooled ratio (companion only)."""
    k = sel & (pm["D"] > 0)
    n, d = pm["N"][k], pm["D"][k]
    m = len(n)
    if m < 2:
        return {"meetings": int(m)}
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, m))
    for i in range(n_boot):
        W[i] = np.bincount(rng.integers(0, m, m), minlength=m)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (W @ n) / (W @ d)
    b = np.where(np.isfinite(b), b, np.inf)
    return {"meetings": int(m), "rr": float(n.sum() / d.sum()), "lb90": float(np.quantile(b, 0.05)), "ub90": float(np.quantile(b, 0.95))}


def qmle(N: np.ndarray, D: np.ndarray, h0: float) -> dict:
    """Poisson QMLE with offset: exp(b) = sum N / sum D; CR1 meeting-clustered SE of b; z of ln RR against ln h0."""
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
