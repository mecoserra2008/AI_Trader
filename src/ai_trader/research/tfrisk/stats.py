"""TFRISK frozen statistics (block TFRISK; frozen at the premise commit, before any statistic on a target).

AUD-SIG-TFSESS  log variance ratio L_s = ln(sum r^2 / sum sigma^2) over the symbol-hours of session class s; r = ln(C / O) of
                the 1h LAST bar, sigma = the house 1h stop sigma known at the bar's open (robust_bc sig_next of the previous
                bar). Symbol-day cluster bootstrap; analytic companion: delta-method ratio-estimator SE with symbol-day
                clusters. Floor arm: y = ln(r^2 + (0.1 sigma)^2) - ln sigma^2, mean by session (descriptive).
AUD-CORR-TF     D = rho_cash - rho_live per (symbol, daily origin): rho_live as atx live btc_corr (720 h of 1h LAST bars with
                open < origin, common open_ts, consecutive-common-bar log returns, Pearson iff >= 300); rho_cash the same
                returns restricted to bars in us_cash (session of the bar midpoint), Pearson iff >= 60. Statistic: median D.
                Day-block bootstrap (moving blocks of 30 origins; all symbols of an origin together); analytic companion:
                mean D over the daily cross-sectional means with a Newey-West (lag 30) SE.
AUD-D3-TFPX     RR = the Mantel-Haenszel rate ratio of 5m jumps in BTC-elevated vs other bins over (symbol x session class x
                UTC hour) strata (the matched observed / expected of the ideation; the plain O / E is reported beside it).
                Symbol-day cluster bootstrap; analytic companion: the Greenland-Robins SE of ln RR.
"""

from __future__ import annotations

import math

import numpy as np

N_BOOT = 2000
SEED = 20261229
FLOOR_K = 0.1


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def p_upper(boot: np.ndarray, point: float, h0: float) -> float:
    """One-sided bootstrap p for H1: theta > h0 (centred percentile: share of draws with theta* - point >= point - h0)."""
    b = boot[np.isfinite(boot)]
    if not len(b) or not np.isfinite(point):
        return float("nan")
    return float((1 + np.sum(b - point >= point - h0)) / (len(b) + 1))


def p_lower(boot: np.ndarray, point: float, h0: float) -> float:
    """One-sided bootstrap p for H1: theta < h0."""
    b = boot[np.isfinite(boot)]
    if not len(b) or not np.isfinite(point):
        return float("nan")
    return float((1 + np.sum(b - point <= point - h0)) / (len(b) + 1))


# ===================================================================================================== AUD-SIG-TFSESS
def log_ratio(r2: np.ndarray, s2: np.ndarray) -> float:
    a, b = float(np.sum(r2)), float(np.sum(s2))
    return math.log(a / b) if a > 0 and b > 0 else float("nan")


def tfsess(r: np.ndarray, sig: np.ndarray, cluster: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """One session class of one segment: point L, bootstrap draws (symbol-day clusters), analytic SE, floor arm mean."""
    ok = np.isfinite(r) & np.isfinite(sig) & (sig > 0)
    r, sig, cluster = r[ok], sig[ok], cluster[ok]
    n = len(r)
    if n == 0:
        return {"n": 0, "clusters": 0, "L": None, "boot": np.array([]), "se_an": None, "floor_mean": None}
    r2, s2 = r * r, sig * sig
    L = log_ratio(r2, s2)
    u, inv = np.unique(cluster, return_inverse=True)
    A = np.bincount(inv, weights=r2)
    B = np.bincount(inv, weights=s2)
    k = len(u)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        a, b = float(A @ w), float(B @ w)
        boot[i] = math.log(a / b) if a > 0 and b > 0 else np.nan
    # delta method for ln(sum A / sum B) with cluster totals
    ma, mb = A.mean(), B.mean()
    if k > 1 and ma > 0 and mb > 0:
        g = A / ma - B / mb
        se = float(np.sqrt(np.var(g, ddof=1) / k))
    else:
        se = None
    y = np.log(r2 + (FLOOR_K * sig) ** 2) - np.log(s2)
    return {"n": int(n), "clusters": int(k), "L": L, "boot": boot, "se_an": se, "floor_mean": float(np.mean(y))}


def tfsess_rule(res: dict, h0: float, target: float, direction: str = "up") -> dict:
    """Part rule. up (cash arm): pass iff lb95 > h0, point >= target, p < 0.05; fail iff ub95 < h0.
    down (closed arm): pass iff ub95 < target (= ln 0.67) and p < 0.05; fail iff lb95 > target."""
    L, b = res.get("L"), res.get("boot")
    if L is None or b is None or not len(b) or not np.isfinite(L):
        return {"L": L, "lb95": None, "ub95": None, "p": None, "p_an": None, "pass": False, "fail": False, "n": res.get("n", 0)}
    lb, ub = float(np.nanquantile(b, 0.05)), float(np.nanquantile(b, 0.95))
    se = res.get("se_an")
    if direction == "up":
        p = p_upper(b, L, h0)
        p_an = norm_sf((L - h0) / se) if se else None
        ok = lb > h0 and L >= target and p < 0.05
        bad = ub < h0
    else:
        p = p_lower(b, L, target)
        p_an = norm_sf((target - L) / se) if se else None
        ok = ub < target and p < 0.05
        bad = lb > target
    return {"L": L, "ratio": math.exp(L), "lb95": lb, "ub95": ub, "p": p, "p_an": p_an, "pass": bool(ok), "fail": bool(bad),
            "n": res["n"], "clusters": res["clusters"], "se_an": se, "floor_mean": res.get("floor_mean")}


# ======================================================================================================== AUD-CORR-TF
def pearson(a: np.ndarray, b: np.ndarray, min_n: int) -> float | None:
    if len(a) < min_n:
        return None
    sa, sb = np.std(a), np.std(b)
    if sa == 0 or sb == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def corr_pair(ts: np.ndarray, ca: np.ndarray, cb: np.ndarray, cash: np.ndarray, origin: int, window_ms: int, min_live: int = 300,
              min_cash: int = 60) -> tuple[float | None, float | None, int, int]:
    """ts: bar opens (ms) of the symbol's bars that BTC also has (common bars, sorted), ca / cb closes, cash: bar in us_cash.
    Bars with open in [origin - window, origin); consecutive-common-bar log returns (live.rs aligned_log_returns)."""
    m = (ts >= origin - window_ms) & (ts < origin) & (ca > 0) & (cb > 0)
    t, a, b, c = ts[m], ca[m], cb[m], cash[m]
    if len(t) < 2:
        return None, None, 0, 0
    ra, rb = np.diff(np.log(a)), np.diff(np.log(b))
    cc = c[1:]
    rl = pearson(ra, rb, min_live)
    rc = pearson(ra[cc], rb[cc], min_cash)
    return rl, rc, int(len(ra)), int(cc.sum())


def block_boot_median(day: np.ndarray, d: np.ndarray, *, block: int = 30, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Moving-block bootstrap of origin days (all symbols of a day together): median of D over the resampled rows."""
    days = np.unique(day)
    nd = len(days)
    if nd == 0:
        return np.array([])
    idx = {x: np.where(day == x)[0] for x in days}
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    bl = min(block, nd)
    nb = int(math.ceil(nd / bl))
    for i in range(n_boot):
        starts = rng.integers(0, nd - bl + 1, nb)
        sel = np.concatenate([np.arange(s, s + bl) for s in starts])[:nd]
        rows = np.concatenate([idx[days[j]] for j in sel])
        out[i] = np.median(d[rows])
    return out


def nw_se(x: np.ndarray, lag: int) -> float | None:
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return None
    e = x - x.mean()
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return math.sqrt(max(v, 0.0) / n)


def corr_rule(day: np.ndarray, d: np.ndarray, h0: float = 0.05, target: float = 0.15, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Part rule: pass iff lb95 > h0, median >= target, p < 0.05; fail iff ub95 < h0."""
    ok = np.isfinite(d)
    day, d = day[ok], d[ok]
    if len(d) == 0:
        return {"n": 0, "days": 0, "median": None, "pass": False, "fail": False, "p": None, "p_an": None}
    med = float(np.median(d))
    b = block_boot_median(day, d, n_boot=n_boot, seed=seed)
    lb, ub = float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))
    p = p_upper(b, med, h0)
    dm = np.array([d[day == x].mean() for x in np.unique(day)])
    se = nw_se(dm, 30)
    p_an = norm_sf((dm.mean() - h0) / se) if se else None
    return {"n": int(len(d)), "days": int(len(np.unique(day))), "median": med, "mean": float(d.mean()), "lb95": lb, "ub95": ub, "p": p,
            "p_an": p_an, "se_nw_mean": se, "pass": bool(lb > h0 and med >= target and p < 0.05), "fail": bool(ub < h0)}


# ======================================================================================================== AUD-D3-TFPX
def rr_cells(y: np.ndarray, el: np.ndarray, cell: np.ndarray) -> tuple[float, float, float]:
    """RR = observed elevated jumps / expected (cell's non-elevated rate x elevated bins). Cells without non-elevated bins
    drop out. Returns (RR, observed, expected)."""
    u, inv = np.unique(cell, return_inverse=True)
    k = len(u)
    n_ne = np.bincount(inv, weights=(~el).astype(float), minlength=k)
    y_ne = np.bincount(inv, weights=(y & ~el).astype(float), minlength=k)
    n_e = np.bincount(inv, weights=el.astype(float), minlength=k)
    y_e = np.bincount(inv, weights=(y & el).astype(float), minlength=k)
    keep = n_ne > 0
    exp_ = float(np.sum(n_e[keep] * y_ne[keep] / n_ne[keep]))
    obs = float(np.sum(y_e[keep]))
    return (obs / exp_ if exp_ > 0 else float("nan")), obs, exp_


def mh_rr(y: np.ndarray, el: np.ndarray, strata: np.ndarray) -> tuple[float, float | None]:
    """Mantel-Haenszel rate ratio (person-time = bins) with the Greenland-Robins variance of ln RR."""
    u, inv = np.unique(strata, return_inverse=True)
    k = len(u)
    a = np.bincount(inv, weights=(y & el).astype(float), minlength=k)      # exposed events
    b = np.bincount(inv, weights=(y & ~el).astype(float), minlength=k)     # unexposed events
    t1 = np.bincount(inv, weights=el.astype(float), minlength=k)
    t0 = np.bincount(inv, weights=(~el).astype(float), minlength=k)
    T = t1 + t0
    m = (t1 > 0) & (t0 > 0)
    a, b, t1, t0, T = a[m], b[m], t1[m], t0[m], T[m]
    R = float(np.sum(a * t0 / T))
    S = float(np.sum(b * t1 / T))
    if R <= 0 or S <= 0:
        return float("nan"), None
    var = float(np.sum(t1 * t0 * (a + b) / T ** 2)) / (R * S)
    return R / S, math.sqrt(var)


def d3_boot_mh(y: np.ndarray, el: np.ndarray, strata: np.ndarray, cluster: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Symbol-day cluster bootstrap of the Mantel-Haenszel rate ratio (counts aggregated per cluster x stratum)."""
    key = np.stack([cluster, strata])
    _, inv = np.unique(key, axis=1, return_inverse=True)
    inv = inv.ravel()
    g = int(inv.max()) + 1
    cl_of = np.zeros(g, dtype=np.int64)
    cl_of[inv] = cluster
    st_of = np.zeros(g, dtype=np.int64)
    st_of[inv] = strata
    a = np.bincount(inv, weights=(y & el).astype(float), minlength=g)
    b = np.bincount(inv, weights=(y & ~el).astype(float), minlength=g)
    t1 = np.bincount(inv, weights=el.astype(float), minlength=g)
    t0 = np.bincount(inv, weights=(~el).astype(float), minlength=g)
    _, cinv = np.unique(cl_of, return_inverse=True)
    kc = int(cinv.max()) + 1
    _, sinv = np.unique(st_of, return_inverse=True)
    ks = int(sinv.max()) + 1
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, kc, kc), minlength=kc)[cinv].astype(float)
        A = np.bincount(sinv, weights=w * a, minlength=ks)
        B = np.bincount(sinv, weights=w * b, minlength=ks)
        T1 = np.bincount(sinv, weights=w * t1, minlength=ks)
        T0 = np.bincount(sinv, weights=w * t0, minlength=ks)
        T = T1 + T0
        m = (T1 > 0) & (T0 > 0)
        R = float(np.sum(A[m] * T0[m] / T[m]))
        S = float(np.sum(B[m] * T1[m] / T[m]))
        out[i] = R / S if S > 0 else np.nan
    return out


def d3_rule(y: np.ndarray, el: np.ndarray, strata: np.ndarray, cluster: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Part rule (TOST style) on the Mantel-Haenszel rate ratio over (symbol x session class x UTC hour) strata (the
    matched 'observed / expected' of the ideation, without the zero-rate-cell bias of a plain O / E in sparse cells):
    supports iff ub95 < 1.5, RR <= 1.25 and p_tost < 0.05 (H0 RR >= 1.5); contradicts iff lb95 > 1.25. Bootstrap:
    symbol-day clusters; analytic companion: the Greenland-Robins SE of ln RR. The plain O / E (rr_cells) is reported."""
    mh, se = mh_rr(y, el, strata)
    oe, obs, exp_ = rr_cells(y, el, strata)
    base = {"rr": mh if np.isfinite(mh) else None, "oe_rr": oe if np.isfinite(oe) else None, "obs": obs, "exp": exp_, "n_bins": int(len(y)),
            "n_jumps": int(y.sum()), "n_elevated": int(el.sum()), "jumps_elevated": int((y & el).sum())}
    if not np.isfinite(mh) or mh <= 0:
        return {**base, "pass": False, "fail": False, "p": None, "p_an": None}
    b = d3_boot_mh(y, el, strata, cluster, n_boot=n_boot, seed=seed)
    lb, ub = float(np.nanquantile(b, 0.05)), float(np.nanquantile(b, 0.95))
    lb_ = np.log(b[np.isfinite(b) & (b > 0)])
    p = p_lower(lb_, math.log(mh), math.log(1.5))
    p_an = norm_sf((math.log(1.5) - math.log(mh)) / se) if se else None
    return {**base, "lb95": lb, "ub95": ub, "p": p, "mh_se_ln": se, "p_an": p_an,
            "pass": bool(ub < 1.5 and mh <= 1.25 and p < 0.05), "fail": bool(lb > 1.25)}


# ================================================================================================== verdict combination
def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
    contradicts iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None)
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sidak(p, n: int):
    return None if p is None else float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))
