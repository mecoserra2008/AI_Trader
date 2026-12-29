"""SESSIG frozen statistics (frozen at the premise commit, before any statistic on a SESSIG target).

First passage (AUD-TFSTOP-HIT, AUD-TFSTOP-SESS): an origin at every 1h bar open t with the house sigma sig_t known at t;
entry = the LAST open of bar t; stop log distance D = k x sig_t x sqrt(H) (house) or k x sig_t x sqrt(f(origin session))
x sqrt(H) (session sigma, origin factor) or k x sig_t x sqrt(sum_j f(ses_mid of bar t+j)) (window factor arm); long hit iff
min(low of bars t .. t+H-1) <= entry x exp(-D), short hit iff max(high) >= entry x exp(D) (bar extremes; LAST, or MARK for
the trigger arm); an origin counts only when all H bars exist at consecutive hours. y = (hit_long + hit_short) / 2.
Rates are ratio estimators sum y / n over origins; the cash-minus-all difference g = rate(us_cash origins) - rate(all
origins) (origin class = session_of at the origin instant). Inference: symbol-day cluster bootstrap (B 2,000; the same
cluster draws for every arm of a segment, so arms are paired), centred percentile p; analytic companion: delta-method SE
of the difference of ratio estimators over symbol-day cluster totals (the cluster-robust linear probability model on a
cash dummy, expressed as cash minus all).
Variance ratios (AUD-SIG-TF4H, MEC-TFWKND-GAP, TRT-TFSESS): tfrisk.stats.tfsess (L = ln(sum r^2 / sum sigma^2), cluster
bootstrap, delta-method companion), reused read-only.
"""

from __future__ import annotations

import math

import numpy as np

from . import common as C


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def p_upper(boot: np.ndarray, point: float, h0: float) -> float:
    """One-sided bootstrap p for H1: theta > h0 (centred percentile)."""
    b = np.asarray(boot, float)
    b = b[~np.isnan(b)]
    if not len(b) or point is None or not np.isfinite(point):
        return float("nan")
    return float((1 + np.sum(b - point >= point - h0)) / (len(b) + 1))


def p_lower(boot: np.ndarray, point: float, h0: float) -> float:
    """One-sided bootstrap p for H1: theta < h0 (centred percentile; +inf draws never count as <=)."""
    b = np.asarray(boot, float)
    b = b[~np.isnan(b)]
    if not len(b) or point is None or not np.isfinite(point):
        return float("nan")
    return float((1 + np.sum(b - point <= point - h0)) / (len(b) + 1))


def q(boot: np.ndarray, a: float) -> float | None:
    b = np.asarray(boot, float)
    b = b[~np.isnan(b)]
    return float(np.quantile(b, a)) if len(b) else None


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def sidak(p: float | None, n: int) -> float | None:
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(n, 1))


def wilson(k: float, n: float, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ====================================================================================================== first passage
def first_passage(hours: np.ndarray, entry: np.ndarray, hi: np.ndarray, lo: np.ndarray, D: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """hours: integer hour index of each bar (ts // H1), sorted unique; entry: entry price per origin (bar t's open); hi / lo:
    the extremes used for the trigger per bar; D: log stop distance per origin. Returns (valid, hit_long, hit_short)."""
    hours = np.asarray(hours, np.int64)
    n = len(hours)
    valid = np.zeros(n, bool)
    hl = np.zeros(n, bool)
    hs = np.zeros(n, bool)
    if n == 0:
        return valid, hl, hs
    h0 = hours[0]
    span = int(hours[-1] - h0) + 1
    gh = np.full(span + H, np.nan)
    gl = np.full(span + H, np.nan)
    gh[hours - h0] = hi
    gl[hours - h0] = lo
    from numpy.lib.stride_tricks import sliding_window_view as sw

    wh = sw(gh, H)[: span]
    wl = sw(gl, H)[: span]
    idx = hours - h0
    WH, WL = wh[idx], wl[idx]
    ok = np.isfinite(WH).all(axis=1) & np.isfinite(WL).all(axis=1) & np.isfinite(D) & (D > 0) & np.isfinite(entry) & (entry > 0)
    mx = np.where(ok, np.nanmax(np.where(np.isfinite(WH), WH, -np.inf), axis=1), np.nan)
    mn = np.where(ok, np.nanmin(np.where(np.isfinite(WL), WL, np.inf), axis=1), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = ok & (np.log(mn / entry) <= -D)
        hs = ok & (np.log(mx / entry) >= D)
    return ok, hl, hs


def window_close(hours: np.ndarray, close: np.ndarray, H: int) -> np.ndarray:
    """Close of bar t + H - 1 per origin t (NaN when that bar is missing)."""
    hours = np.asarray(hours, np.int64)
    if not len(hours):
        return np.array([])
    h0 = hours[0]
    span = int(hours[-1] - h0) + 1
    g = np.full(span + H, np.nan)
    g[hours - h0] = close
    return g[hours - h0 + H - 1]


def window_factor_sum(hours: np.ndarray, f_bar: np.ndarray, H: int) -> np.ndarray:
    """sum_j f(bar t + j), j = 0..H-1 (NaN if a bar is missing): the window-integrated session variance multiplier."""
    hours = np.asarray(hours, np.int64)
    if not len(hours):
        return np.array([])
    from numpy.lib.stride_tricks import sliding_window_view as sw

    h0 = hours[0]
    span = int(hours[-1] - h0) + 1
    g = np.full(span + H, np.nan)
    g[hours - h0] = f_bar
    return sw(g, H)[: span][hours - h0].sum(axis=1)


# ====================================================================================== cluster bootstrap (paired)
def cluster_index(cluster: np.ndarray) -> tuple[np.ndarray, int]:
    u, inv = np.unique(cluster, return_inverse=True)
    return inv.astype(np.int64), len(u)


def boot_weights(k: int, n_boot: int = C.N_BOOT, seed: int = C.SEED, chunk: int = 250):
    """Yields (n x k) float arrays of multinomial cluster counts, n_boot rows in all (seeded: same draws every call)."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        w = np.zeros((m, k), np.float32)
        for i in range(m):
            w[i] = np.bincount(rng.integers(0, k, k), minlength=k)
        done += m
        yield w


def totals(inv: np.ndarray, k: int, y: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums of y and counts over rows where sel (y finite)."""
    s = sel & np.isfinite(y)
    A = np.bincount(inv[s], weights=y[s], minlength=k)
    N = np.bincount(inv[s], minlength=k).astype(float)
    return A, N


def diff_parts(inv: np.ndarray, k: int, y: np.ndarray, cash: np.ndarray, base: np.ndarray) -> dict:
    """Cluster totals for g = rate(cash) - rate(base) (base = all origins, or e.g. weekend for the weekend arm: then the
    difference is rate(cash-mask) - rate(base-mask), both masks passed)."""
    Ac, Nc = totals(inv, k, y, cash)
    Ab, Nb = totals(inv, k, y, base)
    return {"Ac": Ac, "Nc": Nc, "Ab": Ab, "Nb": Nb}


def diff_point(t: dict) -> tuple[float, float, float]:
    rc = t["Ac"].sum() / t["Nc"].sum() if t["Nc"].sum() > 0 else float("nan")
    rb = t["Ab"].sum() / t["Nb"].sum() if t["Nb"].sum() > 0 else float("nan")
    return rc - rb, rc, rb


def diff_influence(t: dict) -> np.ndarray:
    """Per-cluster influence of g (delta method; var(g) ~ var(z) / k)."""
    g, rc, rb = diff_point(t)
    mc, mb = t["Nc"].mean(), t["Nb"].mean()
    return (t["Ac"] - rc * t["Nc"]) / mc - (t["Ab"] - rb * t["Nb"]) / mb


def diff_boot(parts: dict[str, dict], k: int, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict[str, np.ndarray]:
    """Paired bootstrap draws of g for every arm in `parts` (same cluster weights)."""
    out = {a: [] for a in parts}
    for w in boot_weights(k, n_boot, seed):
        for a, t in parts.items():
            nc, nb = w @ t["Nc"], w @ t["Nb"]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[a].append((w @ t["Ac"]) / nc - (w @ t["Ab"]) / nb)
    return {a: np.concatenate(v).astype(float) for a, v in out.items()}


def gap_rule(t: dict, boot: np.ndarray, h0: float = 0.02, target: float = 0.05) -> dict:
    """AUD-TFSTOP-HIT part rule on g: pass iff lb95 > h0, g >= target, p < 0.05 (Holm applied by the caller); fail iff
    ub95 < h0. TOST arm |g| < h0 (washout): p_tost = max(p(g > -h0), p(g < h0))."""
    g, rc, rb = diff_point(t)
    k = len(t["Nc"])
    z = diff_influence(t)
    se = float(np.sqrt(np.var(z, ddof=1) / k)) if k > 1 else float("nan")
    lb, ub = q(boot, 0.05), q(boot, 0.95)
    p = p_upper(boot, g, h0)
    p_an = norm_sf((g - h0) / se) if se and se > 0 and np.isfinite(g) else float("nan")
    pt = max(p_upper(boot, g, -h0), p_lower(boot, g, h0))
    pt_an = max(norm_sf((g + h0) / se), norm_sf((h0 - g) / se)) if se and se > 0 and np.isfinite(g) else float("nan")
    nc, nb = float(t["Nc"].sum()), float(t["Nb"].sum())
    return {"g": g, "rate_cash": rc, "rate_base": rb, "n_cash": nc, "n_base": nb, "clusters": int(k), "lb95": lb, "ub95": ub,
            "p": p, "p_an": p_an, "se_an": se, "p_tost": pt, "p_tost_an": pt_an,
            "wilson_cash": wilson(float(t["Ac"].sum()), nc), "wilson_base": wilson(float(t["Ab"].sum()), nb),
            "point_ok": bool(np.isfinite(g) and g >= target), "lb_ok": bool(lb is not None and lb > h0), "fail": bool(ub is not None and ub < h0)}


def ratio_rule(th: dict, ts: dict, bh: np.ndarray, bs: np.ndarray, h0: float = 0.5, min_gap: float = 0.02, margin: float = 0.02) -> dict:
    """AUD-TFSTOP-SESS part rule on R = g_session / g_house (paired draws): evaluated only if g_house >= min_gap (else 'no
    gap to halve': neither pass nor fail); draws with g_house* <= 0 get R* = +inf (conservative). pass iff ub95 < h0 and
    p(H0: R >= h0) < 0.05 (Holm by the caller); fail iff lb95 > h0. Equivalence arm |g_session| < margin (TOST)."""
    gh, _, _ = diff_point(th)
    gs, _, _ = diff_point(ts)
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = np.where(bh > 0, bs / bh, np.inf)
    R = gs / gh if gh and np.isfinite(gh) and gh != 0 else float("nan")
    k = len(th["Nc"])
    zh, zs = diff_influence(th), diff_influence(ts)
    se = float(np.sqrt(np.var((zs - R * zh) / gh, ddof=1) / k)) if k > 1 and np.isfinite(R) and gh else float("nan")
    evaluable = bool(np.isfinite(gh) and gh >= min_gap)
    lb, ub = q(rb, 0.05), q(rb, 0.95)
    p = p_lower(rb, R, h0) if evaluable else float("nan")
    p_an = norm_sf((h0 - R) / se) if evaluable and se and se > 0 else float("nan")
    zt = diff_influence(ts)
    se_s = float(np.sqrt(np.var(zt, ddof=1) / k)) if k > 1 else float("nan")
    pt = max(p_upper(bs, gs, -margin), p_lower(bs, gs, margin))
    pt_an = max(norm_sf((gs + margin) / se_s), norm_sf((margin - gs) / se_s)) if se_s and se_s > 0 else float("nan")
    return {"R": R, "g_house": gh, "g_session": gs, "evaluable": evaluable, "lb95": lb, "ub95": ub, "p": p, "p_an": p_an, "se_an": se,
            "p_tost": pt, "p_tost_an": pt_an, "g_session_lb95": q(bs, 0.05), "g_session_ub95": q(bs, 0.95),
            "share_draws_gh_le0": float(np.mean(~(bh > 0))),
            "ub_ok": bool(evaluable and ub is not None and ub < h0), "fail": bool(evaluable and lb is not None and lb > h0)}


# ================================================================================================= variance ratios
def lr_rule(res: dict, h0: float, target: float, direction: str = "up") -> dict:
    """tfrisk.stats.tfsess result -> rule. up: pass iff lb95 > h0 and L >= target (p for H0 L <= h0); fail iff ub95 < h0.
    down: pass iff ub95 < h0 and L <= target (p for H0 L >= h0); fail iff lb95 > h0."""
    L, b = res.get("L"), res.get("boot")
    if L is None or b is None or not len(b) or not np.isfinite(L):
        return {"L": L, "n": res.get("n", 0), "clusters": res.get("clusters", 0), "lb95": None, "ub95": None, "p": None, "p_an": None,
                "point_ok": False, "bound_ok": False, "fail": False}
    lb, ub = q(b, 0.05), q(b, 0.95)
    se = res.get("se_an")
    if direction == "up":
        p = p_upper(b, L, h0)
        p_an = norm_sf((L - h0) / se) if se else float("nan")
        point_ok, bound_ok, fail = L >= target, lb > h0, ub < h0
    else:
        p = p_lower(b, L, h0)
        p_an = norm_sf((h0 - L) / se) if se else float("nan")
        point_ok, bound_ok, fail = L <= target, ub < h0, lb > h0
    return {"L": L, "ratio": math.exp(L), "n": res["n"], "clusters": res["clusters"], "lb95": lb, "ub95": ub, "p": p, "p_an": p_an,
            "se_an": se, "floor_mean": res.get("floor_mean"), "point_ok": bool(point_ok), "bound_ok": bool(bound_ok), "fail": bool(fail)}


def log_ratio(r: np.ndarray, sig: np.ndarray) -> float | None:
    ok = np.isfinite(r) & np.isfinite(sig) & (sig > 0)
    a, b = float(np.sum(r[ok] ** 2)), float(np.sum(sig[ok] ** 2))
    return math.log(a / b) if a > 0 and b > 0 else None


# ======================================================================================================= trait
def spearman_trait(x: np.ndarray, y: np.ndarray, *, rho_point: float = 0.5, rho_min: float = 0.3, n_boot: int = C.N_BOOT,
                   seed: int = C.SEED) -> dict:
    """Spearman rho of per-symbol values (Part A vs Part B). Permutation p (H0 rho <= 0; floor 1 / (B + 1)); Fisher z with
    SE 1 / sqrt(n - 3): one-sided p of rho > 0, the 90 % band (lb90 = tanh(z - 1.645 SE)), p(rho < rho_min); symbol bootstrap
    (B 2,000) percentile band and the centred p for H0 rho <= rho_min. pass iff p_perm < 0.05, rho >= rho_point and Fisher
    lb90 > rho_min; contra iff the Fisher p of rho < rho_min is < 0.05."""
    from scipy.stats import norm, rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        return {"n": n, "rho": None, "pass": False, "contra": False}
    rx, ry = rankdata(x), rankdata(y)

    def rho_of(a, b):
        a = (a - a.mean()) / a.std()
        b = (b - b.mean()) / b.std()
        return float(np.mean(a * b))

    rho = rho_of(rx, ry)
    rng = np.random.default_rng(seed)
    perm = np.array([rho_of(rx, ry[rng.permutation(n)]) for _ in range(n_boot)])
    p_perm = float((1 + np.sum(perm >= rho)) / (1 + n_boot))
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        a, b = rankdata(x[i]), rankdata(y[i])
        bs.append(rho_of(a, b) if a.std() > 0 and b.std() > 0 else np.nan)
    bs = np.array(bs)
    se = 1.0 / math.sqrt(max(n - 3, 1))
    zr = math.atanh(max(min(rho, 0.999999), -0.999999))
    lb90 = math.tanh(zr - 1.6448536269514722 * se)
    p_f = float(norm.sf(zr / se))
    p_lt = float(norm.cdf((zr - math.atanh(rho_min)) / se))
    return {"n": n, "rho": rho, "p_perm": p_perm, "p_fisher": p_f, "fisher_lb90": lb90, "fisher_ub90": math.tanh(zr + 1.6448536269514722 * se),
            "p_lt_rho_min_fisher": p_lt, "boot_lb90": q(bs, 0.05), "boot_ub90": q(bs, 0.95), "p_boot_gt_rho_min": p_upper(bs, rho, rho_min),
            "pass": bool(p_perm < 0.05 and rho >= rho_point and lb90 > rho_min), "contra": bool(p_lt < 0.05)}


def two_part(pa: bool, fa: bool, pb: bool, fb: bool) -> tuple[str, str, str]:
    """IS / Part A supports iff it passes, contradicts iff it fails; HO / Part B supports iff A supports and B passes,
    contradicts iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive."""
    va = "supports" if pa else ("contradicts" if fa else "inconclusive")
    vb = "supports" if (pa and pb) else ("contradicts" if fb else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov
