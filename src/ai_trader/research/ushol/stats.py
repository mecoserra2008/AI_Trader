"""USHOL statistics (frozen at the premise commit).

diffs        per holiday x_h = ln v(H) - mean ln v(matched days) (>= MIN_MATCHED matched days holding a value).
clusters     holidays within CLUSTER_DAYS calendar days share a bootstrap cluster.
boot         cluster bootstrap of the mean of x: (lb90, ub90) = the 5 % and 95 % percentiles.
null_pool    the design null's pool: x_d of ordinary weekdays (not a NYSE holiday, not a release day, >= MIN_MATCHED matched days)
             keyed by (segment, weekday); a pseudo-holiday set draws one ordinary day per holiday from its (segment, weekday)
             key (PS-1(d): same weekday mix, real log values).
cry_rule     the registered reading (MEC-USHOL-CRY / MEC-USHOL-BTCD): pooled lr < 0, cluster-bootstrap ub90 < 0 and lr < the pooled
             design null's q05, and no segment with lb90 > 0 (each segment >= MIN_CELL holidays); contradicts iff pooled lb90 > 0
             and lr > the pooled design null's q95 (calibrated at the premise).
sigma_cell   OSA-USHOL-SIGMA: per holiday day the coin-mean QLIKE of H = 0.64 A and A = 1.33 x 24 sigma_1h^2 against RV24;
             z_d = QL_H - 0.99 QL_A, d_d = QL_H - QL_A; means and day-iid SEs (days are the clusters).
sigma_rule   supports iff zbar + M_PASS SE_z < 0; contradicts iff dbar - M_CONTRA SE_d > 0 (multipliers calibrated at the premise).
"""

from __future__ import annotations

from datetime import date

import numpy as np

from ai_trader.research.ushol import common as C
from ai_trader.research.ushol import data as D


def diffs(days: list[date], val: dict, hol: set, cal: dict, rule: str, read_event: bool = True) -> list[dict]:
    out = []
    for d in days:
        if d not in val:
            continue
        m = [x for x in D.matched(d, hol, cal, rule) if x in val]
        if len(m) < C.MIN_MATCHED:
            continue
        e = {"date": d, "wd": d.weekday(), "n_matched": len(m)}
        if read_event:
            e["x"] = float(np.log(val[d]) - np.mean(np.log([val[x] for x in m])))
        out.append(e)
    return out


def clusters(days: list[date]) -> np.ndarray:
    order = np.argsort(np.array([d.toordinal() for d in days]))
    cl = np.zeros(len(days), int)
    g, prev = -1, None
    for i in order:
        if prev is None or (days[i] - prev).days > C.CLUSTER_DAYS:
            g += 1
        cl[i] = g
        prev = days[i]
    return cl


def boot(x: np.ndarray, cl: np.ndarray, reps: int, seed) -> tuple[float, float]:
    x, cl = np.asarray(x, float), np.asarray(cl, int)
    if len(x) == 0:
        return float("nan"), float("nan")
    u = np.unique(cl)
    sums = np.array([x[cl == g].sum() for g in u])
    cnts = np.array([(cl == g).sum() for g in u])
    rng = C.rng(seed)
    idx = rng.integers(0, len(u), size=(reps, len(u)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


def null_pool(seg_of, val: dict, hol: set, cal: dict, rule: str, start: date, end: date) -> dict:
    from datetime import timedelta

    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    pool: dict = {}
    d = start
    while d < end:
        if d.weekday() < 5 and d not in hol and d not in rel:
            s = seg_of(d)
            if s is not None:
                e = diffs([d], val, hol, cal, rule)
                if e:
                    pool.setdefault((s, d.weekday()), []).append(e[0]["x"])
        d += timedelta(days=1)
    return {k: np.array(v) for k, v in pool.items()}


def null_draws(keys: list[tuple], pool: dict, reps: int, seed) -> np.ndarray:
    """Means of pseudo-holiday sets: one ordinary day per key (segment, weekday), with replacement."""
    rng = C.rng(seed)
    tot = np.zeros(reps)
    for k in set(keys):
        n = keys.count(k)
        arr = pool[k]
        tot += arr[rng.integers(0, len(arr), size=(reps, n))].sum(1)
    return tot / max(len(keys), 1)


def cry_rule(segs: dict, null_pooled: np.ndarray, seed, reps: int = C.N_BOOT, null_seg: dict | None = None) -> dict:
    """segs: {segment: (x array, cluster ids)} of the pooled reading's segments. Clusters are made unique per segment."""
    xs, cls, per, off = [], [], {}, 0
    for i, (s, (x, cl)) in enumerate(segs.items()):
        x, cl = np.asarray(x, float), np.asarray(cl, int)
        lb, ub = boot(x, cl, reps, (seed, 1, i))
        per[s] = {"n": int(len(x)), "lr": float(x.mean()) if len(x) else None, "lb90": lb, "ub90": ub,
                  "evaluable": bool(len(x) >= C.MIN_CELL)}
        if null_seg is not None and s in null_seg:
            per[s]["null_q05"] = float(np.quantile(null_seg[s], 0.05))
            per[s]["null_q95"] = float(np.quantile(null_seg[s], 0.95))
            per[s]["p_low"] = float((1 + (null_seg[s] <= x.mean()).sum()) / (len(null_seg[s]) + 1)) if len(x) else None
        xs.append(x)
        cls.append(cl + off)
        off += int(cl.max()) + 1 if len(cl) else 0
    x, cl = np.concatenate(xs), np.concatenate(cls)
    lr = float(x.mean())
    lb, ub = boot(x, cl, reps, (seed, 0))
    q05 = float(np.quantile(null_pooled, 0.05))
    p_low = float((1 + (null_pooled <= lr).sum()) / (len(null_pooled) + 1))
    p_high = float((1 + (null_pooled >= lr).sum()) / (len(null_pooled) + 1))
    all_eval = all(v["evaluable"] for v in per.values()) and len(x) >= C.MIN_CELL
    no_contra_seg = not any(v["evaluable"] and v["lb90"] > 0 for v in per.values())
    passed = bool(all_eval and lr < 0 and ub < 0 and lr < q05 and no_contra_seg)
    q95 = float(np.quantile(null_pooled, 0.95))
    contra = bool(len(x) >= C.MIN_CELL and lb > 0 and lr > q95)          # calibrated (premise: the bare lb90 clause rejected 5.5 %)
    return {"n": int(len(x)), "lr": lr, "lb90": lb, "ub90": ub, "null_q05": q05, "null_q95": q95, "null_median": float(np.median(null_pooled)),
            "p_low": p_low, "p_high": p_high, "segments": per, "all_evaluable": all_eval, "pass": passed, "contra": contra,
            "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def ql(u: np.ndarray) -> np.ndarray:
    """QLIKE of a forecast f against RV with u = RV / f: u - ln u - 1."""
    return u - np.log(u) - 1.0


def day_ql(u: np.ndarray, factor: float = C.HOL_FACTOR) -> tuple[float, float]:
    """Coin-mean QLIKE of A (u = RV / A) and of H = factor^2 A on one day."""
    return float(ql(u).mean()), float(ql(u / factor ** 2).mean())


def sigma_cell(qa: np.ndarray, qh: np.ndarray) -> dict:
    qa, qh = np.asarray(qa, float), np.asarray(qh, float)
    n = len(qa)
    z, d = qh - (1 - C.MARGIN) * qa, qh - qa
    se = (lambda v: float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"))
    return {"n_days": n, "ql_A": float(qa.mean()) if n else None, "ql_H": float(qh.mean()) if n else None,
            "zbar": float(z.mean()) if n else None, "se_z": se(z), "dbar": float(d.mean()) if n else None, "se_d": se(d),
            "ratio": float(qh.mean() / qa.mean()) if n else None}


def sigma_rule(cell: dict, m_pass: float, m_contra: float) -> dict:
    if cell["n_days"] < C.MIN_CELL:
        return {"pass": False, "contra": False, "verdict": "inconclusive", "why": "fewer than 3 days"}
    p = bool(cell["zbar"] + m_pass * cell["se_z"] < 0)
    c = bool(cell["dbar"] - m_contra * cell["se_d"] > 0)
    return {"pass": p, "contra": c, "verdict": "supports" if p else "contradicts" if c else "inconclusive",
            "m_pass": m_pass, "m_contra": m_contra,
            "p_cal": C.norm_cdf(cell["zbar"] / cell["se_z"] * C.Z95 / m_pass) if cell["se_z"] and cell["se_z"] > 0 else None}
