"""TFSESSX frozen statistics (frozen at the premise commit, before any statistic on a TFSESSX target).

Variance ratios (REP-TFSESS-ES, REP-TF4H-ES and their arms): L = ln(sum r^2 / sum sigma^2) over the scored bars of a class
(tfrisk.stats.log_ratio's ratio of sums), the bars of ES and NQ pooled; day totals A_d = sum r^2, B_d = sum sigma^2 per
trade date. Inference: stationary bootstrap of trade dates (Politis-Romano, mean block 5 trading days, circular; B 2,000),
centred percentile p for H1 L > h0; lb95 / ub95 = the 5 % / 95 % quantiles of the draws (tfrisk's convention). Analytic
companion: delta method on ln(sum A / sum B) with day influence z_d = A_d / mean A - B_d / mean B and a Newey-West (lag 5)
long-run variance. Reported arm: iid day clusters.
Open-hour ratio (REP-TFOPEN-ETF): per symbol ln G_s = ln(sum_d r_open^2) - ln(median over the hours h in 10:30 .. 14:30 ET of
sum_d r_h^2), days = complete NYSE days whose previous trading day's last bar exists; pooled ln G = mean over symbols (equal
weights); the same stationary day draws for every symbol (days resampled jointly). Analytic companion: delta method with each
symbol's median hour fixed at its point value, day influence = mean_s (A_sd / mean A_s - B_sd / mean B_s), Newey-West lag 5.
Stop-hit ratio (MEC-TFOPEN-SPAN): first passage of a k = 3 house-sigma stop (D = k sig sqrt(H), H = 4 bars; long and short,
y = (hit_long + hit_short) / 2; sessig.stats.first_passage) at every origin with a complete window; ratio = rate(spanning) /
rate(not spanning) with Haldane-corrected rates (hits + 0.5) / (origins + 1); day totals; stationary day bootstrap; analytic: delta method on ln ratio, Newey-West lag 5.
Transfer (OSA-TFSESS-XFER): futures multipliers m_b = exp(L_b) per weekday bucket from REP-TFSESS-ES's IS (pooled ES + NQ);
on the perps L'_b = ln(sum r^2 / sum m_b sigma^2) = L_b(perp) - L_b(fut); gain = mean over the weekday buckets of
|L_b(perp)| - |L'_b|; symbol-day cluster bootstrap (iid, B 2,000), the same draws for every bucket; analytic: delta method
(cluster influence, signs fixed at the point).
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def p_upper(boot: np.ndarray, point: float, h0: float) -> float:
    """One-sided bootstrap p for H1: theta > h0 (centred percentile: share of draws with theta* - point >= point - h0)."""
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    if not len(b) or point is None or not np.isfinite(point):
        return float("nan")
    return float((1 + np.sum(b - point >= point - h0)) / (len(b) + 1))


def p_lower(boot: np.ndarray, point: float, h0: float) -> float:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    if not len(b) or point is None or not np.isfinite(point):
        return float("nan")
    return float((1 + np.sum(b - point <= point - h0)) / (len(b) + 1))


def q(boot: np.ndarray, a: float) -> float | None:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float(np.quantile(b, a)) if len(b) else None


def nw_lrv(z: np.ndarray, lag: int = C.NW_LAG) -> float:
    """Newey-West (Bartlett) long-run variance of a mean-zero-ed series."""
    z = np.asarray(z, float)
    n = len(z)
    if n < 3:
        return float("nan")
    e = z - z.mean()
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return max(v, 0.0)


# ================================================================================================== bootstrap weights
def stationary_weights(n: int, n_boot: int = C.N_BOOT, block: float = C.BLOCK, seed: int = C.SEED, chunk: int = 250):
    """Yields (m x n) float32 arrays of day counts from the circular stationary bootstrap (mean block `block`)."""
    rng = np.random.default_rng(seed)
    p = 1.0 / block
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        w = np.zeros((m, n), np.float32)
        for i in range(m):
            idx = np.empty(n, np.int64)
            idx[0] = rng.integers(0, n)
            new = rng.random(n) < p
            starts = rng.integers(0, n, n)
            for j in range(1, n):
                idx[j] = starts[j] if new[j] else (idx[j - 1] + 1) % n
            w[i] = np.bincount(idx, minlength=n)
        done += m
        yield w


def iid_weights(n: int, n_boot: int = C.N_BOOT, seed: int = C.SEED, chunk: int = 250):
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        w = np.zeros((m, n), np.float32)
        for i in range(m):
            w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
        done += m
        yield w


# ======================================================================================================= ratio of sums
def day_totals(day: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per day (sorted unique) sums of a and b."""
    u, inv = np.unique(np.asarray(day).astype(str), return_inverse=True)
    return u, np.bincount(inv, weights=a, minlength=len(u)), np.bincount(inv, weights=b, minlength=len(u))


def ratio_test(A: np.ndarray, B: np.ndarray, h0: float, direction: str = "up", n_boot: int = C.N_BOOT, seed: int = C.SEED,
               iid_arm: bool = False, return_boot: bool = False) -> dict:
    """ln(sum A / sum B) over day totals (ordered by date). up: H1 L > h0, pass iff lb95 > h0 and p < 0.05, fail iff
    ub95 < h0. down: H1 L < h0, pass iff ub95 < h0 and p < 0.05, fail iff lb95 > h0."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    n = len(A)
    if n < 2 or A.sum() <= 0 or B.sum() <= 0:
        return {"L": None, "ratio": None, "days": int(n), "pass": False, "fail": False, "p": None, "p_an": None}
    L = math.log(A.sum() / B.sum())
    boot = []
    for w in stationary_weights(n, n_boot, seed=seed):
        a, b = w @ A, w @ B
        with np.errstate(divide="ignore", invalid="ignore"):
            boot.append(np.log(a / b))
    boot = np.concatenate(boot).astype(float)
    z = A / A.mean() - B / B.mean()
    se = math.sqrt(nw_lrv(z) / n)
    lb, ub = q(boot, 0.05), q(boot, 0.95)
    if direction == "up":
        p = p_upper(boot, L, h0)
        p_an = norm_sf((L - h0) / se) if se > 0 else float("nan")
        ok, bad = bool(lb is not None and lb > h0 and p < 0.05), bool(ub is not None and ub < h0)
    else:
        p = p_lower(boot, L, h0)
        p_an = norm_sf((h0 - L) / se) if se > 0 else float("nan")
        ok, bad = bool(ub is not None and ub < h0 and p < 0.05), bool(lb is not None and lb > h0)
    out = {"L": L, "ratio": math.exp(L), "lb95": lb, "ub95": ub, "ratio_lb95": math.exp(lb) if lb is not None else None,
           "ratio_ub95": math.exp(ub) if ub is not None else None, "p": p, "p_an": p_an, "se_an": se, "days": int(n),
           "h0": h0, "pass": ok, "fail": bad}
    if return_boot:
        out["boot"] = boot
    if iid_arm:
        bi = []
        for w in iid_weights(n, n_boot, seed=seed + 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                bi.append(np.log((w @ A) / (w @ B)))
        bi = np.concatenate(bi).astype(float)
        out["iid_day"] = {"lb95": q(bi, 0.05), "ub95": q(bi, 0.95), "p": p_upper(bi, L, h0) if direction == "up" else p_lower(bi, L, h0)}
    return out


def ratio_point(r: np.ndarray, sig: np.ndarray) -> float | None:
    r2, s2 = np.square(r), np.square(sig)
    ok = np.isfinite(r2) & np.isfinite(s2)
    a, b = float(r2[ok].sum()), float(s2[ok].sum())
    return math.log(a / b) if a > 0 and b > 0 else None


def ratio_quick(A: np.ndarray, B: np.ndarray, h0: float) -> dict:
    """Point and the analytic rule only (null simulations and power: pass iff the analytic one-sided p < 0.05)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    L = math.log(A.sum() / B.sum())
    z = A / A.mean() - B / B.mean()
    se = math.sqrt(nw_lrv(z) / len(A))
    p = norm_sf((L - h0) / se) if se > 0 else float("nan")
    return {"L": L, "se": se, "p_an": p, "pass_an": bool(p < 0.05), "fail_an": bool(L + 1.6449 * se < h0)}


# ======================================================================================================= open-hour ratio
def g_point(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A: (n_days x S) r_open^2 (0 where the symbol-day is not used); B: (n_days x S x H) hour r^2. Returns (lnG_s, h*_s)."""
    num = A.sum(axis=0)
    den = B.sum(axis=0)                              # S x H
    med = np.median(den, axis=1)
    hstar = np.array([int(np.argmin(np.abs(den[s] - med[s]))) for s in range(den.shape[0])])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(num / med), hstar


def g_test(A: np.ndarray, B: np.ndarray, h0: float = C.H0_G, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """REP-TFOPEN-ETF rule: pass iff pooled lb95 > h0, bootstrap p < 0.05 and every symbol's point G_s > 1.5; fail iff
    pooled ub95 < h0."""
    n, S = A.shape
    lg, hstar = g_point(A, B)
    L = float(np.mean(lg))
    boot = []
    for w in stationary_weights(n, n_boot, seed=seed):
        num = w @ A                                       # m x S
        den = np.einsum("md,dsh->msh", w, B)              # m x S x H
        with np.errstate(divide="ignore", invalid="ignore"):
            boot.append(np.mean(np.log(num / np.median(den, axis=2)), axis=1))
    boot = np.concatenate(boot).astype(float)
    z = np.zeros(n)
    for s in range(S):
        a, b = A[:, s], B[:, s, hstar[s]]
        z += (a / a.mean() - b / b.mean()) / S
    se = math.sqrt(nw_lrv(z) / n)
    lb, ub = q(boot, 0.05), q(boot, 0.95)
    p = p_upper(boot, L, h0)
    p_an = norm_sf((L - h0) / se) if se > 0 else float("nan")
    per = np.exp(lg)
    sym_ok = bool(np.all(per > C.G_SYMBOL_MIN))
    return {"L": L, "G": math.exp(L), "lb95": lb, "ub95": ub, "G_lb95": math.exp(lb) if lb is not None else None,
            "G_ub95": math.exp(ub) if ub is not None else None, "p": p, "p_an": p_an, "se_an": se, "days": int(n),
            "G_symbol": per.tolist(), "median_hour_index": hstar.tolist(), "symbols_above_1_5": sym_ok,
            "pass": bool(lb is not None and lb > h0 and p < 0.05 and sym_ok), "fail": bool(ub is not None and ub < h0)}


def g_quick(A: np.ndarray, B: np.ndarray, h0: float = C.H0_G) -> dict:
    n, S = A.shape
    lg, hstar = g_point(A, B)
    L = float(np.mean(lg))
    z = np.zeros(n)
    for s in range(S):
        a, b = A[:, s], B[:, s, hstar[s]]
        z += (a / a.mean() - b / b.mean()) / S
    se = math.sqrt(nw_lrv(z) / n)
    p = norm_sf((L - h0) / se) if se > 0 else float("nan")
    return {"L": L, "se": se, "p_an": p, "pass_an": bool(p < 0.05 and np.all(np.exp(lg) > C.G_SYMBOL_MIN)), "fail_an": bool(L + 1.6449 * se < h0)}


# ======================================================================================================= stop-hit ratio
def span_totals(day: np.ndarray, y: np.ndarray, span: np.ndarray) -> dict:
    u, inv = np.unique(np.asarray(day).astype(str), return_inverse=True)
    k = len(u)
    return {"days": u, "Ys": np.bincount(inv, weights=y * span, minlength=k), "Ns": np.bincount(inv, weights=span.astype(float), minlength=k),
            "Yn": np.bincount(inv, weights=y * ~span, minlength=k), "Nn": np.bincount(inv, weights=(~span).astype(float), minlength=k)}


HALDANE = (0.5, 1.0)          # rate = (hits + 0.5) / (origins + 1) in each class: a zero hit count keeps the ratio finite


def _rate(y, n) -> float:
    return (y + HALDANE[0]) / (n + HALDANE[1])


def span_test(t: dict, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """MEC-TFOPEN-SPAN arm rule on the Haldane-corrected rate ratio: pass iff ratio >= 3, lb95 > 1.5 and p(H0 ratio <= 1.5)
    < 0.05; fail iff ub95 < 1.5."""
    Ys, Ns, Yn, Nn = t["Ys"], t["Ns"], t["Yn"], t["Nn"]
    n = len(Ys)
    out = {"days": int(n), "n_span": float(Ns.sum()), "n_other": float(Nn.sum()), "hits_span": float(Ys.sum()), "hits_other": float(Yn.sum())}
    if Ns.sum() == 0 or Nn.sum() == 0:
        return out | {"ratio": None, "pass": False, "fail": False, "p": None, "p_an": None}
    rs, rn = _rate(Ys.sum(), Ns.sum()), _rate(Yn.sum(), Nn.sum())
    R = rs / rn
    boot = []
    for w in stationary_weights(n, n_boot, seed=seed):
        boot.append(np.log(_rate(w @ Ys, w @ Ns) / _rate(w @ Yn, w @ Nn)))
    boot = np.concatenate(boot).astype(float)
    z = n * ((Ys - rs * Ns) / (Ys.sum() + HALDANE[0]) - (Yn - rn * Nn) / (Yn.sum() + HALDANE[0]))
    se = math.sqrt(nw_lrv(z) / n)
    lr, h0 = math.log(R), math.log(C.SPAN_LB)
    lb, ub = q(boot, 0.05), q(boot, 0.95)
    p = p_upper(boot, lr, h0)
    p_an = norm_sf((lr - h0) / se) if se > 0 else float("nan")
    return out | {"rate_span": float(rs), "rate_other": float(rn), "raw_rate_span": float(Ys.sum() / Ns.sum()), "raw_rate_other": float(Yn.sum() / Nn.sum()),
                  "ratio": float(R), "lb95": math.exp(lb) if lb is not None else None,
                  "ub95": math.exp(ub) if ub is not None else None, "p": p, "p_an": p_an, "se_an_log": se,
                  "pass": bool(R >= C.SPAN_RATIO and lb is not None and math.exp(lb) > C.SPAN_LB and p < 0.05),
                  "fail": bool(ub is not None and math.exp(ub) < C.SPAN_LB)}


def span_quick(t: dict) -> dict:
    Ys, Ns, Yn, Nn = t["Ys"], t["Ns"], t["Yn"], t["Nn"]
    if Ns.sum() == 0 or Nn.sum() == 0:
        return {"ratio": None, "pass_an": False, "fail_an": False}
    n = len(Ys)
    rs, rn = _rate(Ys.sum(), Ns.sum()), _rate(Yn.sum(), Nn.sum())
    z = n * ((Ys - rs * Ns) / (Ys.sum() + HALDANE[0]) - (Yn - rn * Nn) / (Yn.sum() + HALDANE[0]))
    se = math.sqrt(nw_lrv(z) / n)
    lr = math.log(rs / rn)
    return {"ratio": rs / rn, "se_log": se, "pass_an": bool(rs / rn >= C.SPAN_RATIO and lr - 1.6449 * se > math.log(C.SPAN_LB)),
            "fail_an": bool(lr + 1.6449 * se < math.log(C.SPAN_LB))}


def first_passage(hours, entry, hi, lo, D, H):
    from ai_trader.research.sessig.stats import first_passage as fp

    return fp(np.asarray(hours, np.int64), entry, hi, lo, D, H)


def span_origins(hours: np.ndarray, o: np.ndarray, hi: np.ndarray, lo: np.ndarray, sig: np.ndarray, k: float = C.SPAN_K,
                 H: int = C.SPAN_H) -> tuple[np.ndarray, np.ndarray]:
    """Per origin (bar open): valid and y = (hit_long + hit_short) / 2 for D = k sig sqrt(H)."""
    D = k * sig * math.sqrt(H)
    ok, hl, hs = first_passage(hours, o, hi, lo, D, H)
    return ok, (hl.astype(float) + hs.astype(float)) / 2


# ============================================================================================================ transfer
def xfer_test(ses: np.ndarray, cl: np.ndarray, r2: np.ndarray, s2: np.ndarray, Lfut: dict, n_boot: int = C.N_BOOT, seed: int = C.SEED,
              fut_boot: dict | None = None) -> dict:
    """OSA-TFSESS-XFER rule: supports iff every weekday bucket's L'_b and its 90 % interval lie inside BAND and the gain's
    p < 0.05; contradicts iff the cash bucket's 90 % interval lies wholly outside BAND."""
    lo_b, hi_b = C.BAND
    u, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    k = len(u)
    A, B, res = {}, {}, {}
    for b in C.WEEKDAY_BUCKETS:
        m = ses == b
        A[b] = np.bincount(inv[m], weights=r2[m], minlength=k)
        B[b] = np.bincount(inv[m], weights=s2[m], minlength=k)
    Lh = {b: math.log(A[b].sum() / B[b].sum()) for b in C.WEEKDAY_BUCKETS}
    Lp = {b: Lh[b] - Lfut[b] for b in C.WEEKDAY_BUCKETS}
    gain = float(np.mean([abs(Lh[b]) - abs(Lp[b]) for b in C.WEEKDAY_BUCKETS]))
    rng = np.random.default_rng(seed)
    dh = {b: np.empty(n_boot) for b in C.WEEKDAY_BUCKETS}
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        for b in C.WEEKDAY_BUCKETS:
            dh[b][i] = math.log((w @ A[b]) / (w @ B[b]))
    dp = {b: dh[b] - Lfut[b] for b in C.WEEKDAY_BUCKETS}
    dg = np.mean([np.abs(dh[b]) - np.abs(dp[b]) for b in C.WEEKDAY_BUCKETS], axis=0)
    infl = np.zeros(k)
    for b in C.WEEKDAY_BUCKETS:
        zb = A[b] / A[b].mean() - B[b] / B[b].mean()
        infl += (np.sign(Lh[b]) - np.sign(Lp[b])) * zb / len(C.WEEKDAY_BUCKETS)
        res[b] = {"L_house": Lh[b], "ratio_house": math.exp(Lh[b]), "L_fut": Lfut[b], "m_fut": math.exp(Lfut[b]), "L_xfer": Lp[b],
                  "ratio_xfer": math.exp(Lp[b]), "q05": q(dp[b], 0.05), "q95": q(dp[b], 0.95), "bars": int((ses == b).sum()),
                  "se_an": math.sqrt(np.var(zb, ddof=1) / k)}
        res[b]["inside"] = bool(lo_b <= Lp[b] <= hi_b and res[b]["q05"] >= lo_b and res[b]["q95"] <= hi_b)
    se_g = float(np.sqrt(np.var(infl, ddof=1) / k))
    p = p_upper(dg, gain, 0.0)
    p_an = norm_sf(gain / se_g) if se_g > 0 else float("nan")
    cash = res["us_cash"]
    out = {"buckets": res, "gain": gain, "gain_q05": q(dg, 0.05), "gain_q95": q(dg, 0.95), "p": p, "p_an": p_an, "se_an_gain": se_g,
           "clusters": int(k), "all_inside": all(res[b]["inside"] for b in C.WEEKDAY_BUCKETS),
           "pass": bool(all(res[b]["inside"] for b in C.WEEKDAY_BUCKETS) and p < 0.05),
           "fail": bool(cash["q05"] > hi_b or cash["q95"] < lo_b)}
    if fut_boot is not None:       # arm: the futures fit's own uncertainty propagated (independent draws)
        n = min(n_boot, min(len(v) for v in fut_boot.values()))
        arm = {}
        for b in C.WEEKDAY_BUCKETS:
            d = dh[b][:n] - np.asarray(fut_boot[b])[:n]
            arm[b] = {"q05": q(d, 0.05), "q95": q(d, 0.95), "inside": bool(q(d, 0.05) >= lo_b and q(d, 0.95) <= hi_b)}
        out["arm_fut_uncertainty"] = arm
    return out


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """tfrisk.stats.two_part: IS supports iff it passes, contradicts iff it fails; HO supports iff IS supports and HO passes,
    contradicts iff HO fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive."""
    from ai_trader.research.tfrisk.stats import two_part as tp

    return tp(a_pass, a_fail, b_pass, b_fail)
