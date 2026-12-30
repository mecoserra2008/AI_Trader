"""FOMCX statistics (frozen at the premise commit).

Ratio ids (REP-D2FOMC-ES, MEC-FOMCDAY-ETF): RR = sum over pairs of S / sum over pairs of bbar (bbar = the pair's mean baseline
value), a ratio of sums. Release-cluster bootstrap: events drawn with replacement with all their instruments, B 10,000, seed
common.SEED (+ offsets); lb95 / ub95 = the 5 / 95 % quantiles of RR* (one-sided bounds); p = (1 + #{RR* <= h0}) / (B + 1).
GLM companion: Poisson quasi-likelihood of every event-day and baseline-day value (scaled to bp^2) on an event-day indicator with
pair fixed effects, event-clustered sandwich SEs; beta = ln RR; p_an = 1 - Phi((beta - ln h0) / se).
  REP-D2FOMC-ES: a segment passes iff RR >= 1.5 and lb95 > 1.2; fails iff ub95 < 1.2 (D2GATE's rule).
  MEC-FOMCDAY-ETF: an era passes iff RR > 1.0 and lb95 > 1.0; fails iff ub95 < 1.0.
Mean id (REP-IEV-CPI): mean of lev = ln w1(D) - mean ln w1(matched) over events (PS-1(d) amendment; O6F's iev an arm); event bootstrap of the mean (B 10,000); lb95 / ub95 the 5 / 95 % quantiles;
p = (1 + #{mean* <= 0}) / (B + 1); an era passes iff mean > 0 and lb95 > 0; fails iff ub95 < 0. Companions: t statistic,
Student-t location (o6fomc.analyse.tloc).
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


# ============================================================================================================ ratio
def _agg(pairs: list[dict], S_key: str = "S") -> tuple[np.ndarray, np.ndarray, list[str]]:
    ev = sorted({p["event"] for p in pairs})
    pos = {e: i for i, e in enumerate(ev)}
    A, B = np.zeros(len(ev)), np.zeros(len(ev))
    for p in pairs:
        A[pos[p["event"]]] += float(p[S_key])
        B[pos[p["event"]]] += float(np.mean(p["b"]))
    return A, B, ev


def boot_ratio(A: np.ndarray, B: np.ndarray, n_boot: int, seed) -> np.ndarray:
    m = len(A)
    if m == 0:
        return np.zeros(0)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    step = 2000
    for s in range(0, n_boot, step):
        k = min(step, n_boot - s)
        idx = rng.integers(0, m, (k, m))
        out[s:s + k] = A[idx].sum(1) / B[idx].sum(1)
    return out


def glm(pairs: list[dict], h0: float) -> dict:
    import statsmodels.api as sm

    y, x, g, cl = [], [], [], []
    ev = {e: i for i, e in enumerate(sorted({p["event"] for p in pairs}))}
    for j, p in enumerate(pairs):
        y.append(float(p["S"]) * 1e8)
        x.append(1.0)
        g.append(j)
        cl.append(ev[p["event"]])
        for v in p["b"]:
            y.append(float(v) * 1e8)
            x.append(0.0)
            g.append(j)
            cl.append(ev[p["event"]])
    y, x, g, cl = np.array(y), np.array(x), np.array(g), np.array(cl)
    if len(set(cl)) < 2 or y.sum() <= 0:
        return {"beta": None, "se": None, "rr": None, "p_an": 1.0}
    X = np.column_stack([x] + [(g == j).astype(float) for j in range(len(pairs))])
    try:
        res = sm.GLM(y, X, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": cl}, maxiter=200)
        beta, se = float(res.params[0]), float(res.bse[0])
    except Exception as e:  # noqa: BLE001
        return {"beta": None, "se": None, "rr": None, "p_an": 1.0, "error": str(e)[:200]}
    z = (beta - math.log(h0)) / se if se > 0 else float("nan")
    return {"beta": beta, "se": se, "rr": math.exp(beta), "ci90": [math.exp(beta - 1.645 * se), math.exp(beta + 1.645 * se)],
            "p_an": C.norm_sf(z) if math.isfinite(z) else 1.0, "n_obs": len(y), "clusters": len(set(cl))}


def ratio_rule(pairs: list[dict], h0: float, h1: float | None, n_boot: int = C.N_BOOT, seed=C.SEED, with_glm: bool = True,
               strict_gt: bool = False) -> dict:
    """Registered ratio statistics and pass / fail flags. h1 None: the point condition is RR > h0 (MEC-FOMCDAY-ETF)."""
    out = {"pairs": len(pairs), "events": len({p["event"] for p in pairs}),
           "instruments": sorted({p["inst"] for p in pairs}), "n_base_mean": float(np.mean([len(p["b"]) for p in pairs])) if pairs else None}
    if not pairs:
        out.update({"rr": None, "lb95": None, "ub95": None, "p": 1.0, "pass": False, "fail": False})
        return out
    A, B, ev = _agg(pairs)
    rr = float(A.sum() / B.sum())
    d = boot_ratio(A, B, n_boot, seed)
    lb, ub = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    p = float((1 + np.sum(d <= h0)) / (n_boot + 1))
    p_opp = float((1 + np.sum(d >= h0)) / (n_boot + 1))
    point = (rr >= h1) if h1 is not None else (rr > h0)
    out.update({"rr": rr, "ln_rr": math.log(rr) if rr > 0 else None, "lb95": lb, "ub95": ub, "ci90": [lb, ub], "p": p, "p_opp": p_opp,
                "se_ln_rr": float(np.std(np.log(d[d > 0]))) if np.sum(d > 0) > 2 else None,
                "pass": bool(point and lb > h0), "fail": bool(ub < h0),
                "per_event_ratio": {e: float(a / b) if b > 0 else None for e, a, b in zip(ev, A, B, strict=True)}})
    if with_glm:
        out["glm"] = glm(pairs, h0)
    return out


# ============================================================================================================ mean
def boot_mean(v: np.ndarray, n_boot: int, seed) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = len(v)
    out = np.empty(n_boot)
    step = 2000
    for s in range(0, n_boot, step):
        k = min(step, n_boot - s)
        out[s:s + k] = v[rng.integers(0, m, (k, m))].mean(1)
    return out


def mean_rule(v, n_boot: int = C.N_BOOT, seed=C.SEED, companions: bool = True) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    out = {"n": len(v)}
    if len(v) < 2:
        out.update({"mean": float(v.mean()) if len(v) else None, "lb95": None, "ub95": None, "p": 1.0, "pass": False, "fail": False})
        return out
    d = boot_mean(v, n_boot, seed)
    lb, ub = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    mu = float(v.mean())
    sd = float(np.std(v, ddof=1))
    out.update({"mean": mu, "median": float(np.median(v)), "sd": sd, "lb95": lb, "ub95": ub, "p": float((1 + np.sum(d <= 0)) / (n_boot + 1)),
                "share_pos": float(np.mean(v > 0)), "pass": bool(mu > 0 and lb > 0), "fail": bool(ub < 0)})
    if companions:
        out["t"] = mu / (sd / math.sqrt(len(v))) if sd > 0 else None
        if len(v) >= 5:
            from ai_trader.research.o6fomc.analyse import tloc

            out["tloc"] = tloc(v)
    return out


# ============================================================================================================ verdict logic
def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str]:
    """D2GATE's segment logic: IS supports iff it passes, contradicts iff it fails; HO supports iff IS supports and HO passes,
    contradicts iff HO fails; else inconclusive."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    return va, vb


def eras_is(results: dict[str, dict]) -> tuple[bool, bool]:
    """IS row over the verdict eras: passes iff every era passes, fails iff some era fails."""
    return all(r["pass"] for r in results.values()), any(r["fail"] for r in results.values())


# ============================================================================================================ PS-1(d) nulls
def pseudo_options(pairs: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per event, per candidate pseudo-event date (any baseline date of the event): (A_j, B_j) = sum over the event's pairs
    holding that date (with >= 2 baseline days) of the date's value and of the mean of the pair's other baseline values."""
    by_ev: dict[str, list[dict]] = {}
    for p in pairs:
        by_ev.setdefault(p["event"], []).append(p)
    out = []
    for e in sorted(by_ev):
        dates = sorted({x for p in by_ev[e] for x in p["base"]})
        A, B = [], []
        for j in dates:
            a = b = 0.0
            for p in by_ev[e]:
                if j not in p["base"] or len(p["b"]) < 2:
                    continue
                k = p["base"].index(j)
                a += float(p["b"][k])
                b += float(np.mean([v for i, v in enumerate(p["b"]) if i != k]))
            if b > 0:
                A.append(a)
                B.append(b)
        if A:
            out.append((np.array(A), np.array(B)))
    return out


def pseudo_ratio(pairs: list[dict], inject: float, reps: int, seed) -> np.ndarray:
    """PS-1(d) design null: per rep, per event one baseline date drawn uniformly becomes the event day (value x inject) against
    the pair's other baseline days; returns the reps' RR (ratio of sums)."""
    opts = pseudo_options(pairs)
    rng = np.random.default_rng(seed)
    if len(opts) < 2:
        return np.zeros(0)
    A = np.zeros(reps)
    B = np.zeros(reps)
    for a, b in opts:
        j = rng.integers(0, len(a), reps)
        A += a[j]
        B += b[j]
    return inject * A / B


def pseudo_mean(events: list[dict], delta: float, reps: int, seed, metric: str = "lev") -> np.ndarray:
    """REP-IEV-CPI design null: per rep, per event one matched day becomes the pseudo event (w x (1 + delta)) against the other
    matched days; metric 'lev' (registered) or 'iev' (O6F's); returns the reps' means over events."""
    rng = np.random.default_rng(seed)
    cols = []
    for e in events:
        wm = np.asarray(e["wm"], float)
        if len(wm) < 2:
            continue
        v = []
        for k in range(len(wm)):
            rest = np.delete(wm, k)
            v.append(np.log(wm[k] * (1 + delta)) - np.mean(np.log(rest)) if metric == "lev" else wm[k] * (1 + delta) / rest.mean() - 1.0)
        cols.append(np.array(v))
    if len(cols) < 2:
        return np.zeros(0)
    tot = np.zeros(reps)
    for v in cols:
        tot += v[rng.integers(0, len(v), reps)]
    return tot / len(cols)


def thresholds(pass_dist: np.ndarray, fail_dist: np.ndarray) -> dict:
    """Calibrated thresholds: pass needs the estimate above the 95th percentile of the design null at the H0 boundary; fail
    needs it below the 5th percentile of the design null at the H1 boundary (ratio ids: 1.2 / 1.5; ETF: 1.0 / 1.0; IEV 0 / 0)."""
    return {"pass_q95": float(np.quantile(pass_dist, 0.95)), "fail_q05": float(np.quantile(fail_dist, 0.05)),
            "n_pass_dist": len(pass_dist), "n_fail_dist": len(fail_dist)}


def cal_flags(est: float | None, thr: dict, point: float | None) -> tuple[bool, bool]:
    """(pass, fail) of the calibrated rule: pass iff est > pass_q95 and (point is None or est >= point); fail iff est < fail_q05."""
    if est is None or not np.isfinite(est):
        return False, False
    return bool(est > thr["pass_q95"] and (point is None or est >= point)), bool(est < thr["fail_q05"])


def power_of(dist: np.ndarray, thr: dict, point: float | None) -> float | None:
    if not len(dist):
        return None
    ok = dist > thr["pass_q95"]
    if point is not None:
        ok &= dist >= point
    return float(np.mean(ok))


def null_ratio(pairs: list[dict], h0: float, h1: float | None, reps: int, inject: float = 1.0, n_boot: int = 1000, seed=0) -> dict:
    """The ideation's bootstrap rule applied to design-null pseudo-events (reported: why the rule was amended)."""
    rng = np.random.default_rng(seed)
    opts = pseudo_options(pairs)
    npass = nfail = 0
    rrs = []
    for _ in range(reps):
        A, B = [], []
        for a, b in opts:
            j = int(rng.integers(0, len(a)))
            A.append(a[j] * inject)
            B.append(b[j])
        A, B = np.array(A), np.array(B)
        if len(A) < 2:
            continue
        rr = A.sum() / B.sum()
        d = boot_ratio(A, B, n_boot, rng.integers(1 << 31))
        lb, ub = np.quantile(d, 0.05), np.quantile(d, 0.95)
        point = (rr >= h1) if h1 is not None else (rr > h0)
        npass += bool(point and lb > h0)
        nfail += bool(ub < h0)
        rrs.append(rr)
    rrs = np.array(rrs)
    n = max(len(rrs), 1)
    return {"reps": len(rrs), "inject": inject, "pass_rate": npass / n, "fail_rate": nfail / n,
            "rr_median": float(np.median(rrs)) if len(rrs) else None, "rr_mean": float(np.mean(rrs)) if len(rrs) else None,
            "ln_rr_mean": float(np.mean(np.log(rrs))) if len(rrs) else None,
            "se_ln_rr": float(np.std(np.log(rrs))) if len(rrs) > 2 else None}


def null_mean(events: list[dict], reps: int, delta: float = 0.0, n_boot: int = 1000, seed=0, metric: str = "lev") -> dict:
    """The ideation's bootstrap rule applied to design-null pseudo-events (reported: why the rule was amended)."""
    rng = np.random.default_rng(seed)
    npass = nfail = 0
    means = []
    for _ in range(reps):
        v = []
        for e in events:
            wm = e["wm"]
            if len(wm) < 2:
                continue
            k = int(rng.integers(0, len(wm)))
            rest = [w for i, w in enumerate(wm) if i != k]
            if metric == "lev":
                v.append(float(np.log(wm[k] * (1 + delta)) - np.mean(np.log(rest))))
            else:
                v.append(wm[k] * (1 + delta) / float(np.mean(rest)) - 1.0)
        v = np.array(v)
        if len(v) < 2:
            continue
        d = boot_mean(v, n_boot, rng.integers(1 << 31))
        lb, ub = np.quantile(d, 0.05), np.quantile(d, 0.95)
        npass += bool(v.mean() > 0 and lb > 0)
        nfail += bool(ub < 0)
        means.append(v.mean())
    n = max(len(means), 1)
    return {"reps": len(means), "delta": delta, "pass_rate": npass / n, "fail_rate": nfail / n,
            "mean_null": float(np.mean(means)) if means else None, "sd_of_mean": float(np.std(means)) if means else None}
