"""EUHOL statistics (frozen at the premise commit).

Per day x = ln v(D) - mean ln v(matched) with holopt.stats.diffs (USHOL's 'frozen' matched rule, >= 2 matched days); the
holiday set passed to the matched rule and to the ordinary-day pool is NYSE holidays UNION the registered European days, so
European holidays never enter a matched set or the null pool (the spec's exclusion).

Three null families on real ordinary-day x (no European-holiday value is read to build them):
  D  HOLOPT's design null: one ordinary day per holiday from its (segment, weekday, month) key (holopt.stats.null_draws);
  U  USHOL's design null: one ordinary day per holiday from its (segment, weekday) key;
  P  HOLOPT's cluster-shift placebo worlds: every holiday cluster (within 10 days) shifted by one random +-2 .. +-6 weeks.
Lines: pass = the pooled q05, contradiction = the pooled q95, cell line = each IS cell's q95. The registered lines are the most
conservative over the three families (min q05, max q95, max cell q95). Sizes are measured on independent worlds of each
family (other seeds). The verdict rule is holopt.stats.rule: supports iff every IS cell has >= 3 days, pooled mean < 0 and
< the pass line, and no IS cell above its cell line; contradicts iff pooled mean > the contradiction line.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from ai_trader.research.holopt import stats as HS

from . import common as C


def diffs(days, val: dict, hol: set, cal: dict, read_event: bool = True) -> list[dict]:
    return HS.diffs(days, val, hol, cal, read_event)


def ordinary_x(val: dict, hol: set, cal: dict, start: date, end: date) -> dict:
    return HS.ordinary_x(val, hol, cal, start, end)


def u_pool(xmap: dict) -> dict:
    pool: dict = {}
    for d, x in xmap.items():
        pool.setdefault((C.seg_of(d), d.weekday()), []).append(x)
    return {k: np.asarray(v, float) for k, v in pool.items()}


def u_draws(keys: list[tuple], pool: dict, reps: int, seed) -> np.ndarray:
    """keys are (segment, weekday, month); U ignores the month."""
    rng = np.random.default_rng(flat(seed))
    kk = [(k[0], k[1]) for k in keys]
    tot = np.zeros(reps)
    for k in sorted(set(kk), key=repr):
        n = kk.count(k)
        arr = pool[k]
        tot += arr[rng.integers(0, len(arr), size=(reps, n))].sum(1)
    return tot / max(len(kk), 1)


def flat(seed) -> tuple:
    """A nested tuple of ints flattened (numpy's SeedSequence refuses nested sequences)."""
    if isinstance(seed, list | tuple):
        return tuple(v for x in seed for v in flat(x))
    return (int(seed),)


def worlds(fam: str, days: list[date], keys: list[tuple], segs, xmap: dict, reps: int, seed, delta: float = 0.0) -> dict:
    """{"pooled", "per", "cnt"} of one family (D, U or P) for the event set (days with keys (segment, weekday, month))."""
    seed = flat(seed)
    cnt = {s: sum(1 for k in keys if k[0] == s) for s in segs}
    if fam == "P":
        w = HS.placebo_worlds(days, xmap, reps, seed, delta=delta)
        return {"pooled": w["pooled"], "per": w["per"], "cnt": w["cnt"],
                "meta": {k: w[k] for k in ("n", "clusters", "clusters_used", "dropped_days")}}
    if fam == "D":
        pool = HS.null_pool(xmap)
        f = (lambda ks, sd: HS.null_draws(ks, pool, reps, sd))
    elif fam == "U":
        pool = u_pool(xmap)
        f = (lambda ks, sd: u_draws(ks, pool, reps, sd))
    else:
        raise ValueError(fam)
    pooled = f(keys, seed + (1,)) + delta
    per = {s: f([k for k in keys if k[0] == s], seed + (3, i)) + delta for i, s in enumerate(segs) if cnt[s]}
    return {"pooled": pooled, "per": per, "cnt": cnt}


def most_conservative(thrs: list[dict]) -> dict:
    out = thrs[0]
    for t in thrs[1:]:
        out = HS.widen(out, t)
    return out


def family_lines(days, keys, segs, xmap, seed) -> tuple[dict, dict]:
    """Lines per family (from the line streams) and the most conservative set."""
    fam = {}
    for j, f in enumerate(("D", "U", "P")):
        w = worlds(f, days, keys, segs, xmap, C.N_PLACEBO if f == "P" else C.N_NULL, (seed, 10 + j))
        fam[f] = {"thr": HS.thresholds(w["pooled"], w["per"]), "sd": float(np.std(w["pooled"])), "meta": w.get("meta")}
    return fam, most_conservative([fam[f]["thr"] for f in ("D", "U", "P")])


def eval_worlds(days, keys, segs, xmap, seed, delta: float = 0.0) -> dict:
    """Independent evaluation worlds of each family (seeds differ from the line streams)."""
    return {f: worlds(f, days, keys, segs, xmap, C.N_PLACEBO, (seed, 20 + j), delta) for j, f in enumerate(("D", "U", "P"))}


def rates(w: dict, thr: dict, segs) -> dict:
    return HS.rule_rates(w, thr, segs)


def rule(mean: float, cell_means: dict, cell_n: dict, thr: dict, segs) -> dict:
    return HS.rule(mean, cell_means, cell_n, thr, segs)


def p_low(null: np.ndarray, est: float) -> float:
    return HS.p_low(null, est)


def p_high(null: np.ndarray, est: float) -> float:
    return float((1 + np.sum(null >= est)) / (len(null) + 1))
