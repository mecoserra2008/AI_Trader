"""TFLONG statistics (frozen at the premise commit; unit-tested).

REP-ONGAP-ETF (per segment): G = mean(g^2) / (mean(oc^2) / 6.5) pooled over the ETF-days used = 6.5 sum(g^2) / sum(oc^2)
(every used ETF-day contributes one g and one oc, so the counts cancel). Day clusters (all ETFs of a NYSE day together); the
circular stationary bootstrap of days (mean block 5 trading days, B 2,000) on the day totals; L = ln G; lb95 / ub95 = 5th / 95th
percentiles of the bootstrap G; p = centred percentile p of H0 ln G <= ln 1 (common.p_upper); analytic companion: delta method
with Newey-West (lag 5) on z_d = a_d / mean(a) - b_d / mean(b). Segment passes iff G > 1, lb95 > 1 and p < 0.05; fails iff
ub95 < 1; inconclusive otherwise or with fewer than 60 days.

MEC-WKGAP-ETF (per era): M = [sum(g^2 on Mondays) / n Mondays] / [sum(g^2 on Tuesday .. Friday weekday rows) / n weekday rows],
pooled over the ETF-rows used (a Monday = a plain weekend: Friday -> Monday; post-holiday rows are an arm). Week clusters (ISO
week); the weeks resampled with replacement (B 2,000); lb95 / ub95 / p as above against ln 1.25; delta-method companion on
week totals. Era passes iff M > 1.25, lb95 > 1.25 and p < 0.05; fails iff ub95 < 1.25; inconclusive below 100 pooled
Mondays per ETF on average.

OSA-TFWIN-FACT (per arm): bucket hit rates with the Haldane correction (hits + 0.5) / (origins + 1), hits = (long + short) / 2;
ratio = max / min over buckets; day clusters, stationary bootstrap (B 2,000) of the max / min ratio.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


def ratio_boot(Ad: np.ndarray, Bd: np.ndarray, W: np.ndarray, scale: float = 1.0) -> np.ndarray:
    num = W @ Ad
    den = W @ Bd
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(scale * num / den)


def g_test(A: np.ndarray, B: np.ndarray, h0: float = math.log(C.G_BAR), n_boot: int = C.N_BOOT, seed: int = C.SEED,
           W: np.ndarray | None = None, scale: float = C.CASH_HOURS, min_days: int = C.MIN_DAYS_SEG) -> dict:
    """A, B: (n_days x S) g^2 and oc^2 (zeros where unused). Returns the segment rule's outputs."""
    a, b = np.asarray(A).sum(axis=1), np.asarray(B).sum(axis=1)
    n = len(a)
    if n < min_days or b.sum() <= 0:
        return {"G": None, "days": int(n), "pass": False, "fail": False, "verdict": "inconclusive", "why": f"{n} days < {min_days}"}
    L = math.log(scale * a.sum() / b.sum())
    if W is None:
        W = C.stationary_counts(n, n_boot, seed)
    boot = ratio_boot(a, b, W, scale)
    z = a / a.mean() - b / b.mean()
    se = math.sqrt(C.nw_lrv(z) / n)
    lb, ub = C.q(boot, 0.05), C.q(boot, 0.95)
    p = C.p_upper(boot, L, h0)
    p_an = C.norm_sf((L - h0) / se) if se > 0 else float("nan")
    ok = bool(L > h0 and lb is not None and lb > h0 and p < 0.05)
    fail = bool(ub is not None and ub < h0)
    return {"G": math.exp(L), "L": L, "lb95": math.exp(lb), "ub95": math.exp(ub), "p": p, "p_an": p_an, "se_an_log": se, "days": int(n),
            "etf_days": None, "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def g_quick(A: np.ndarray, B: np.ndarray, W: np.ndarray, h0: float = 0.0, scale: float = C.CASH_HOURS) -> tuple[float, bool, bool]:
    """(G, pass, fail) with the bootstrap rule (null simulations)."""
    a, b = A.sum(axis=1), B.sum(axis=1)
    L = math.log(scale * a.sum() / b.sum())
    boot = ratio_boot(a, b, W, scale)
    lb, ub = np.quantile(boot, 0.05), np.quantile(boot, 0.95)
    p = C.p_upper(boot, L, h0)
    return math.exp(L), bool(L > h0 and lb > h0 and p < 0.05), bool(ub < h0)


def week_totals(A: np.ndarray, N: np.ndarray, kind: np.ndarray, week: np.ndarray, num_kind: str = "monday", den_kind: str = "weekday") -> dict:
    """Per ISO week: sums of g^2 and counts of ETF-rows for the numerator kind and the denominator kind."""
    u, inv = np.unique(week, return_inverse=True)
    k = len(u)
    a, nn = A.sum(axis=1), N.sum(axis=1)
    mn, md = kind == num_kind, kind == den_kind
    return {"weeks": u, "An": np.bincount(inv, weights=a * mn, minlength=k), "Nn": np.bincount(inv, weights=nn * mn, minlength=k),
            "Ad": np.bincount(inv, weights=a * md, minlength=k), "Nd": np.bincount(inv, weights=nn * md, minlength=k)}


def m_point(T: dict, w: np.ndarray | None = None) -> float:
    if w is None:
        return float((T["An"].sum() / T["Nn"].sum()) / (T["Ad"].sum() / T["Nd"].sum()))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (w @ T["An"] / (w @ T["Nn"])) / (w @ T["Ad"] / (w @ T["Nd"]))


def m_test(T: dict, h0: float = math.log(C.M_BAR), n_boot: int = C.N_BOOT, seed: int = C.SEED, W: np.ndarray | None = None,
           min_num: float = 0.0) -> dict:
    k = len(T["weeks"])
    if T["Nn"].sum() < max(min_num, 1) or T["Nd"].sum() < 1:
        return {"M": None, "weeks": int(k), "n_num": float(T["Nn"].sum()), "pass": False, "fail": False, "verdict": "inconclusive",
                "why": f"numerator rows {T['Nn'].sum():.0f} < {min_num:.0f}"}
    M = m_point(T)
    L = math.log(M)
    if W is None:
        W = C.iid_counts(k, n_boot, seed)
    boot = np.log(m_point(T, W))
    mn, md = T["An"].sum() / T["Nn"].sum(), T["Ad"].sum() / T["Nd"].sum()
    z = k * ((T["An"] - mn * T["Nn"]) / (T["Nn"].sum() * mn) - (T["Ad"] - md * T["Nd"]) / (T["Nd"].sum() * md))
    se = math.sqrt(np.var(z, ddof=1) / k)
    lb, ub = C.q(boot, 0.05), C.q(boot, 0.95)
    p = C.p_upper(boot, L, h0)
    p_an = C.norm_sf((L - h0) / se) if se > 0 else float("nan")
    ok = bool(L > h0 and lb is not None and lb > h0 and p < 0.05)
    fail = bool(ub is not None and ub < h0)
    return {"M": M, "L": L, "lb95": math.exp(lb), "ub95": math.exp(ub), "p": p, "p_an": p_an, "se_an_log": se, "weeks": int(k),
            "n_num": float(T["Nn"].sum()), "n_den": float(T["Nd"].sum()), "mean_g2_num": mn, "mean_g2_den": md,
            "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def m_quick(T: dict, W: np.ndarray, h0: float) -> tuple[float, bool, bool]:
    M = m_point(T)
    L = math.log(M)
    boot = np.log(m_point(T, W))
    boot = boot[np.isfinite(boot)]
    lb, ub = np.quantile(boot, 0.05), np.quantile(boot, 0.95)
    p = C.p_upper(boot, L, h0)
    return M, bool(L > h0 and lb > h0 and p < 0.05), bool(ub < h0)


# ============================================================================ stop windows and hit rates
def windows(t: np.ndarray, H: int, max_step: int, allow_weekend: bool) -> tuple[np.ndarray, np.ndarray]:
    """For each bar i (t sorted, ms): idx (n x H) of bars i .. i + H - 1 and valid iff every step between consecutive bars of
    the window is <= max_step ms, or (allow_weekend) a Friday -> Sunday weekend step of at most 51 h. Unit-tested."""
    t = np.asarray(t, np.int64)
    n = len(t)
    step = np.r_[np.diff(t), np.iinfo(np.int64).max]
    ok_step = step <= max_step
    if allow_weekend:
        ok_step |= (step > max_step) & (step <= 51 * C.H1) & weekend_step(t)
    idx = np.arange(n)[:, None] + np.arange(H)[None, :]
    inside = idx[:, -1] < n
    idx = np.minimum(idx, n - 1)
    if H == 1:
        valid = inside.copy()
    else:
        bad = np.cumsum(~ok_step)
        badc = np.r_[0, bad]
        # steps i .. i+H-2 must be ok: count of bad steps in [i, i+H-1)
        nb = badc[np.minimum(np.arange(n) + H - 1, n)] - badc[np.arange(n)]
        valid = inside & (nb == 0)
    return idx, valid


def weekend_step(t: np.ndarray) -> np.ndarray:
    """True where the step from bar i to bar i + 1 runs from a Friday (ET) to a Sunday (ET)."""
    from datetime import UTC, datetime

    t = np.asarray(t, np.int64)
    out = np.zeros(len(t), bool)
    cache: dict[int, int] = {}

    def wd(x: int) -> int:
        k = x // C.H1
        if k not in cache:
            cache[k] = datetime.fromtimestamp(k * 3600, UTC).astimezone(C.NY).isoweekday()
        return cache[k]

    for i in range(len(t) - 1):
        if t[i + 1] - t[i] > 2 * C.H1:
            out[i] = wd(int(t[i])) == 5 and wd(int(t[i + 1])) == 7
    return out


def hits(entry: np.ndarray, hi: np.ndarray, lo: np.ndarray, idx: np.ndarray, valid: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Long / short stop hit within the window (bar extremes of the window bars) for log distance D from the entry price."""
    WH, WL = hi[idx], lo[idx]
    ok = valid & np.isfinite(WH).all(axis=1) & np.isfinite(WL).all(axis=1) & np.isfinite(D) & (D > 0) & np.isfinite(entry) & (entry > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.where(ok, np.nanmax(WH, axis=1), np.nan)
        mn = np.where(ok, np.nanmin(WL, axis=1), np.nan)
        hl = ok & (np.log(mn / entry) <= -D)
        hs = ok & (np.log(mx / entry) >= D)
    return ok, hl, hs


def haldane(y: float, n: float) -> float:
    return (y + 0.5) / (n + 1.0)


def bucket_totals(day: np.ndarray, bucket: np.ndarray, y: np.ndarray, buckets: list[str]) -> dict:
    u, inv = np.unique(np.asarray(day).astype(str), return_inverse=True)
    k = len(u)
    Y = np.zeros((k, len(buckets)))
    N = np.zeros((k, len(buckets)))
    for j, b in enumerate(buckets):
        m = bucket == b
        Y[:, j] = np.bincount(inv[m], weights=y[m], minlength=k)
        N[:, j] = np.bincount(inv[m], minlength=k)
    return {"days": u, "Y": Y, "N": N, "buckets": list(buckets)}


def maxmin_test(T: dict, n_boot: int = C.N_BOOT, seed: int = C.SEED, ratio_bar: float = C.WIN_RATIO, ub_bar: float = C.WIN_UB) -> dict:
    Y, N = T["Y"], T["N"]
    n = Y.shape[0]
    if n < 20 or (N.sum(axis=0) == 0).any():
        return {"ratio": None, "days": int(n), "pass": False, "fail": False, "verdict": "inconclusive"}
    rates = haldane(Y.sum(axis=0), N.sum(axis=0))
    R = float(rates.max() / rates.min())
    W = C.stationary_counts(n, n_boot, seed)
    rb = haldane(W @ Y, W @ N)
    boot = rb.max(axis=1) / rb.min(axis=1)
    lb, ub = C.q(boot, 0.05), C.q(boot, 0.95)
    ok = bool(R < ratio_bar and ub is not None and ub < ub_bar)
    fail = bool(lb is not None and lb > ub_bar)
    return {"ratio": R, "lb95": lb, "ub95": ub, "days": int(n), "rates": dict(zip(T["buckets"], rates.tolist(), strict=True)),
            "origins": dict(zip(T["buckets"], N.sum(axis=0).tolist(), strict=True)), "hits": dict(zip(T["buckets"], Y.sum(axis=0).tolist(), strict=True)),
            "raw_rates": dict(zip(T["buckets"], (Y.sum(axis=0) / N.sum(axis=0)).tolist(), strict=True)),
            "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}
