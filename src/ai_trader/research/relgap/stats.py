"""RELGAP statistics (frozen at the premise commit; unit-tested).

MEC-RELGAP-ETF (per segment): Q = [sum g^2 / n over release-morning ETF-rows] / [sum g^2 / n over control-morning ETF-rows],
pooled over IVV / QQQ / DIA / IWM. Calendar-month clusters (a month's release and control mornings move together, so the
release days keep their own month's vol state); months resampled with replacement (B 2,000); lb95 / ub95 = the 5th / 95th
percentiles of Q*; p = centred percentile p of H0 ln Q <= 0; analytic companion: delta method on month totals. A segment
passes iff Q > 1 and lb95 > 1; fails iff ub95 < 1; inconclusive otherwise or with fewer than 12 release mornings.

AUD-D2-RELHR / MEC-REL0830-ES (per segment): RR = sum_e N_e / sum_e D_e, N_e = the release bar's r^2 summed over the units
of release e, D_e = the same units' baseline means (8 previous same-weekday event-free days, D2GATE's matching). Release-cluster
bootstrap (releases resampled with replacement, all units of a release together, B 10,000); lb95 / ub95 = 5 / 95 % quantiles;
p = (1 + #{RR* <= h0}) / (B + 1); analytic companion: delta method on release totals. A segment passes iff RR >= h1 and
lb95 > h0; fails iff ub95 < h0; inconclusive otherwise or with fewer than 8 releases.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


def p_upper(boot: np.ndarray, point: float, h0: float) -> float:
    """Centred percentile p of H0 theta <= h0 (= tflong.common.p_upper)."""
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    if not len(b):
        return float("nan")
    return float((np.sum(b - point + h0 >= point) + 1) / (len(b) + 1))


def q_point(T: dict, w: np.ndarray | None = None):
    if w is None:
        nr, nc = T["N_rel"].sum(), T["N_ctl"].sum()
        if nr <= 0 or nc <= 0 or T["A_ctl"].sum() <= 0:
            return float("nan")
        return float((T["A_rel"].sum() / nr) / (T["A_ctl"].sum() / nc))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (w @ T["A_rel"] / (w @ T["N_rel"])) / (w @ T["A_ctl"] / (w @ T["N_ctl"]))


def q_test(T: dict, n_boot: int = C.N_BOOT_Q, seed: int = C.SEED, W: np.ndarray | None = None, h0: float = math.log(C.Q_BAR),
           min_rel: int = C.MIN_REL_DAYS) -> dict:
    k = len(T["months"])
    base = {"months": int(k), "rel_days": int(T.get("rel_days", 0)), "rel_rows": float(T["N_rel"].sum()), "ctl_rows": float(T["N_ctl"].sum())}
    if T.get("rel_days", 0) < min_rel or T["N_ctl"].sum() < 1:
        return base | {"Q": None, "pass": False, "fail": False, "verdict": "inconclusive", "why": f"release mornings {T.get('rel_days', 0)} < {min_rel}"}
    Q = q_point(T)
    L = math.log(Q) if Q > 0 else float("-inf")
    if W is None:
        W = C.cluster_counts(k, n_boot, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.log(q_point(T, W))
    mr, mc = T["A_rel"].sum() / T["N_rel"].sum(), T["A_ctl"].sum() / T["N_ctl"].sum()
    z = k * ((T["A_rel"] - mr * T["N_rel"]) / (T["N_rel"].sum() * mr) - (T["A_ctl"] - mc * T["N_ctl"]) / (T["N_ctl"].sum() * mc)) if mr > 0 else np.zeros(k)
    se = math.sqrt(np.var(z, ddof=1) / k) if k > 1 else float("nan")
    lb, ub = C.q(boot, 0.05), C.q(boot, 0.95)
    p = p_upper(boot, L, h0)
    p_an = C.norm_sf((L - h0) / se) if se and se > 0 and np.isfinite(L) else float("nan")
    ok = bool(Q > math.exp(h0) and lb is not None and lb > h0)
    fail = bool(ub is not None and ub < h0)
    return base | {"Q": Q, "L": L, "lb95": math.exp(lb) if lb is not None else None, "ub95": math.exp(ub) if ub is not None else None, "p": p,
                   "p_an": p_an, "se_an_log": se, "mean_g2_rel": mr, "mean_g2_ctl": mc, "pass": ok, "fail": fail,
                   "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def q_quick(T: dict, W: np.ndarray, h0: float = 0.0) -> tuple[float, bool, bool]:
    Q = q_point(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.log(q_point(T, W))
    boot = boot[np.isfinite(boot)]
    lb, ub = np.quantile(boot, 0.05), np.quantile(boot, 0.95)
    return Q, bool(Q > math.exp(h0) and lb > h0), bool(ub < h0)


def rr_boot(N: np.ndarray, D: np.ndarray, W: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (W @ N) / (W @ D)


def rr_test(N: np.ndarray, D: np.ndarray, h0: float, h1: float, n_boot: int = C.N_BOOT_RR, seed: int = C.SEED,
            W: np.ndarray | None = None, min_rel: int = C.MIN_RELEASES, pairs: np.ndarray | None = None) -> dict:
    """N, D: per release totals (releases without a pair are dropped)."""
    N, D = np.asarray(N, float), np.asarray(D, float)
    keep = D > 0
    N, D = N[keep], D[keep]
    m = len(N)
    base = {"releases": int(m), "pairs": int(np.asarray(pairs)[keep].sum()) if pairs is not None else None,
            "N": float(N.sum()), "D": float(D.sum())}
    if m < min_rel:
        return base | {"rr": None, "pass": False, "fail": False, "verdict": "inconclusive", "why": f"releases {m} < {min_rel}"}
    rr = float(N.sum() / D.sum())
    if W is None:
        W = C.cluster_counts(m, n_boot, seed)
    b = rr_boot(N, D, W)
    b = np.where(np.isfinite(b), b, np.inf)
    lb, ub = float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))
    p = float((1 + np.sum(b <= h0)) / (len(b) + 1))
    # delta method on release totals: ln RR, z_e = N_e / mean N - D_e / mean D
    z = N / N.mean() - D / D.mean() if N.mean() > 0 else np.zeros(m)
    se = math.sqrt(np.var(z, ddof=1) / m) if m > 1 else float("nan")
    L = math.log(rr) if rr > 0 else float("-inf")
    p_an = C.norm_sf((L - math.log(h0)) / se) if se and se > 0 and np.isfinite(L) else float("nan")
    ok = bool(rr >= h1 and lb > h0)
    fail = bool(ub < h0)
    return base | {"rr": rr, "lb95": lb, "ub95": ub, "p": p, "p_an": p_an, "se_an_log": se, "pass": ok, "fail": fail,
                   "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def rr_quick(N: np.ndarray, D: np.ndarray, W: np.ndarray, h0: float, h1: float) -> tuple[float, bool, bool]:
    keep = D > 0
    N, D, W = N[keep], D[keep], W[:, keep]
    rr = float(N.sum() / D.sum())
    b = rr_boot(N, D, W)
    b = np.where(np.isfinite(b), b, np.inf)
    lb, ub = np.quantile(b, 0.05), np.quantile(b, 0.95)
    return rr, bool(rr >= h1 and lb > h0), bool(ub < h0)


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """IS supports iff it passes, contradicts iff it fails; HO supports iff IS supports and HO passes, contradicts iff HO
    fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive (D2GATE's rule)."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov


def eras_verdict(res: dict, eras: tuple[str, ...]) -> str:
    """llm_in_sample over several eras: supports iff every era passes, contradicts iff any era fails, else inconclusive."""
    if all(res[e].get("pass") for e in eras):
        return "supports"
    if any(res[e].get("fail") for e in eras):
        return "contradicts"
    return "inconclusive"


def calib_rule(S: float | None, ref: np.ndarray, point_ok: bool, alpha: float = C.P_ALPHA) -> dict:
    """The registered decision rule: S against the placebo reference at the boundary (relgap.placebo). p = (1 + #{ref >= S}) /
    (n + 1), p_low = (1 + #{ref <= S}) / (n + 1); passes iff the point condition holds and p < alpha; fails iff p_low < alpha."""
    r = np.asarray(ref, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if S is None or not np.isfinite(S) or n == 0:
        return {"p_cal": None, "p_low_cal": None, "n_ref": int(n), "pass": False, "fail": False, "verdict": "inconclusive"}
    p = float((1 + np.sum(r >= S)) / (n + 1))
    pl_ = float((1 + np.sum(r <= S)) / (n + 1))
    ok = bool(point_ok and p < alpha)
    fail = bool(pl_ < alpha)
    return {"p_cal": p, "p_low_cal": pl_, "n_ref": int(n), "ref_median": float(np.median(r)), "ref_q95": float(np.quantile(r, 0.95)),
            "ref_q05": float(np.quantile(r, 0.05)), "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}
