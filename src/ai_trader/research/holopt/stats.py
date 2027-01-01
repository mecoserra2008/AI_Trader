"""HOLOPT statistics (frozen at the premise commit).

diffs          per day x = ln v(D) - mean ln v(matched) (USHOL's matched rule 'frozen'; >= 2 matched days holding a value).
ordinary_x     x of every ordinary weekday (not a NYSE holiday, not an FOMC / CPI / NFP day, inside a segment, <= O6F's LAST).
null_pool      the spec's design null: ordinary-day x keyed by (segment, weekday, month); a key with < MIN_POOL days widens to
               months m-1 .. m+1 of the same segment and weekday.
null_draws     means of pseudo-holiday sets (one ordinary day per holiday from its key, with replacement): same weekday and month
               mix, real values (not Gaussian).
placebo_worlds the real-design check (PS-1(d)): every holiday cluster (holidays within CLUSTER_DAYS) is shifted by one random
               k weeks (k in SHIFTS, +-2 .. +-6), keeping weekday, spacing, shared matched windows and about the season; a k is
               valid for a cluster iff every shifted member is an ordinary day of the same segment holding an x.
rule           the registered reading: pass iff every IS cell has >= 3 holidays, pooled mean < 0, pooled mean < the pass line
               (the null's q05) and no IS cell's mean above its cell line (the cell null's q95); contradicts iff pooled mean >
               the contradiction line (the pooled null's q95). HO: passes iff mean < 0 and < its q05; fails iff > its q95.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from . import common as C


def diffs(days, val: dict, hol: set, cal: dict, read_event: bool = True) -> list[dict]:
    out = []
    for d in days:
        if d not in val:
            continue
        m = [x for x in C.matched(d, hol, cal) if x in val]
        if len(m) < C.MIN_MATCHED:
            continue
        e = {"date": d, "seg": C.seg_of(d), "wd": d.weekday(), "month": d.month, "n_matched": len(m)}
        if read_event:
            e["x"] = float(np.log(val[d]) - np.mean(np.log([val[x] for x in m])))
        out.append(e)
    return out


def ordinary_x(val: dict, hol: set, cal: dict, start: date, end: date) -> dict:
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    out = {}
    d = start
    while d < end:
        if d.weekday() < 5 and d not in hol and d not in rel and C.seg_of(d) is not None:
            e = diffs([d], val, hol, cal)
            if e:
                out[d] = e[0]["x"]
        d += timedelta(days=1)
    return out


def null_pool(xmap: dict) -> dict:
    pool: dict = {}
    for d, x in xmap.items():
        pool.setdefault((C.seg_of(d), d.weekday(), d.month), []).append(x)
    return pool


def key_values(key: tuple, pool: dict) -> np.ndarray:
    s, wd, mo = key
    v = list(pool.get(key, []))
    if len(v) < C.MIN_POOL:
        for dm in (-1, 1):
            v += pool.get((s, wd, (mo - 1 + dm) % 12 + 1), [])
    if len(v) < C.MIN_POOL:                                  # last resort: the segment and weekday
        v = [x for (s2, w2, _), xs in pool.items() if s2 == s and w2 == wd for x in xs]
    return np.asarray(v, float)


def null_draws(keys: list[tuple], pool: dict, reps: int, seed) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tot = np.zeros(reps)
    for k in sorted(set(keys), key=repr):            # sorted: set order of str tuples depends on PYTHONHASHSEED
        n = keys.count(k)
        arr = key_values(k, pool)
        tot += arr[rng.integers(0, len(arr), size=(reps, n))].sum(1)
    return tot / max(len(keys), 1)


def clusters(days: list[date], gap: int = C.CLUSTER_DAYS) -> list[list[date]]:
    out: list[list[date]] = []
    for d in sorted(days):
        if out and (d - out[-1][-1]).days <= gap:
            out[-1].append(d)
        else:
            out.append([d])
    return out


def valid_shifts(cl: list[date], xmap: dict) -> list[int]:
    ok = []
    for k in C.SHIFTS:
        sh = [d + timedelta(days=7 * k) for d in cl]
        if all(s in xmap and C.seg_of(s) == C.seg_of(d) for s, d in zip(sh, cl, strict=True)):
            ok.append(k)
    return ok


def placebo_worlds(days: list[date], xmap: dict, reps: int, seed, delta: float = 0.0) -> dict:
    """Per world: pooled mean and per-segment means of the shifted sets (no holiday value is read)."""
    rng = np.random.default_rng(seed)
    cls = clusters(days)
    vs = [valid_shifts(c, xmap) for c in cls]
    use = [(c, v) for c, v in zip(cls, vs, strict=True) if v]
    segs = sorted({C.seg_of(d) for c, _ in use for d in c})
    pooled = np.zeros(reps)
    per = {s: np.zeros(reps) for s in segs}
    cnt = {s: sum(1 for c, _ in use for d in c if C.seg_of(d) == s) for s in segs}
    n = sum(cnt.values())
    for c, v in use:
        ks = np.asarray(v)[rng.integers(0, len(v), size=reps)]
        for d in c:
            s = C.seg_of(d)
            xs = np.array([xmap[d + timedelta(days=7 * int(k))] for k in ks]) + delta
            pooled += xs
            per[s] += xs
    return {"pooled": pooled / max(n, 1), "per": {s: per[s] / cnt[s] for s in segs}, "n": n, "cnt": cnt,
            "clusters": len(cls), "clusters_used": len(use), "dropped_days": sorted(str(d) for c, v in zip(cls, vs, strict=True) if not v for d in c)}


def thresholds(pooled: np.ndarray, per: dict) -> dict:
    return {"pass_q05": float(np.quantile(pooled, 0.05)), "contra_q95": float(np.quantile(pooled, 0.95)),
            "cell_q95": {s: float(np.quantile(v, 0.95)) for s, v in per.items()}}


def widen(a: dict, b: dict) -> dict:
    """The more conservative of two threshold sets."""
    return {"pass_q05": min(a["pass_q05"], b["pass_q05"]), "contra_q95": max(a["contra_q95"], b["contra_q95"]),
            "cell_q95": {s: max(a["cell_q95"][s], b["cell_q95"].get(s, -np.inf)) for s in a["cell_q95"]}}


def rule(pooled_mean: float, cell_means: dict, cell_n: dict, thr: dict, is_segs=C.IS_SEGS) -> dict:
    all_eval = all(cell_n.get(s, 0) >= C.MIN_CELL for s in is_segs)
    hi = [s for s in is_segs if cell_n.get(s, 0) >= C.MIN_CELL and cell_means.get(s) is not None and cell_means[s] > thr["cell_q95"][s]]
    passed = bool(all_eval and pooled_mean < 0 and pooled_mean < thr["pass_q05"] and not hi)
    contra = bool(pooled_mean > thr["contra_q95"])
    return {"pass": passed, "contra": contra, "all_evaluable": all_eval, "cells_above_q95": hi,
            "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def rule_rates(w: dict, thr: dict, is_segs=C.IS_SEGS) -> dict:
    """Pass / contradiction rates of `rule` over placebo or null worlds."""
    reps = len(w["pooled"])
    cell_n = w["cnt"]
    all_eval = all(cell_n.get(s, 0) >= C.MIN_CELL for s in is_segs)
    hi = np.zeros(reps, bool)
    for s in is_segs:
        if s in w["per"] and cell_n.get(s, 0) >= C.MIN_CELL:
            hi |= w["per"][s] > thr["cell_q95"][s]
    p = all_eval & (w["pooled"] < 0) & (w["pooled"] < thr["pass_q05"]) & ~hi
    c = w["pooled"] > thr["contra_q95"]
    return {"pass_rate": float(np.mean(p)), "contra_rate": float(np.mean(c)), "reps": reps}


def ho_rule(mean: float | None, n: int, q05: float, q95: float) -> dict:
    if mean is None or n < C.MIN_CELL:
        return {"pass": False, "fail": False}
    return {"pass": bool(mean < 0 and mean < q05), "fail": bool(mean > q95)}


def two_part(is_pass: bool, is_contra: bool, ho_pass: bool, ho_fail: bool) -> tuple[str, str]:
    va = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vb = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_fail else "inconclusive")
    return va, vb


def p_low(null: np.ndarray, est: float) -> float:
    return float((1 + np.sum(null <= est)) / (len(null) + 1))
