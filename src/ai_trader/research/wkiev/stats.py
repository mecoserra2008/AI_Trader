"""WKIEV statistics (frozen at the premise commit).

lev            per anchor day a with anchor Saturday s(a): x = ln v(a) - mean ln v(matched(s(a)) minus a) (common.sat_matched,
               >= 2 matched days holding a value). a = Saturday (the claim), Sunday (s = a - 1) / Friday (s = a + 1) arms,
               Tuesday (s = a + 4; the relabel worlds, ordinary Tuesdays only).
mbb            moving-block bootstrap of the mean in blocks of consecutive anchors (BLOCK_LEVEL = 4 weeks).
level_lines    four null families for a mean (the more conservative is registered): A the centred 4-week block bootstrap,
               S studentized (t quantile with n_blocks - 1 df on the block-bootstrap se), B the demeaned relabelled-Tuesday
               design null (4-week blocks of real ordinary-Tuesday values, n draws), W the planted-zero worlds (demeaned values
               resampled in 13-week blocks within the cell).
trend          OLS slope of x on t (years since 2020-01-01) and its Newey-West t (lag 4); nulls: P era labels permuted in
               13-week blocks (block contents moved to other block slots, times fixed), T the same permutation on the HAC t,
               W planted-zero-trend worlds (period means removed, residuals resampled in 13-week blocks within each period,
               at the real times). Lines = the more conservative over the families.
holwk          Delta = sum_s w_s (mean lev_hol,s - mean lev_sat,s), w_s = the cell's share of holidays; families: A holiday
               clusters (HOLOPT's 10-day clusters) bootstrapped - Saturday 4-week block bootstrap, PL HOLOPT's cluster-shift
               placebo worlds (centred) - Saturday block bootstrap, S studentized on A's se, W placebo - Saturday
               13-week-block worlds. Lines = the more conservative.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from scipy import stats as SS

from . import common as C


# ============================================================================ rows
def lev(anchors: list[tuple[date, date]], val: dict, hol: set, near: set, read_event: bool = True, last: date = C.LAST,
        split: bool = True, seg: str | None = None) -> list[dict]:
    """anchors = [(day a, anchor Saturday s)]; x = ln v(a) - mean ln v(matched(s) minus a)."""
    out = []
    for a, s in anchors:
        if a not in val or a > last:
            continue
        m = C.sat_matched(s, hol, near, val, exclude=a, last=last, split=split)
        if len(m) < C.MIN_MATCHED:
            continue
        e = {"date": a, "seg": seg or C.seg_of(a), "n_matched": len(m), "t": C.years(a)}
        if read_event:
            e["x"] = float(np.log(val[a]) - np.mean(np.log([val[x] for x in m])))
        out.append(e)
    return out


def saturdays(start: date = date(2020, 1, 4), end: date = C.LAST) -> list[date]:
    d = start
    while d.weekday() != 5:
        d += timedelta(days=1)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def anchors(kind: str, start: date = date(2020, 1, 4), end: date = C.LAST, hol: set | None = None, excl: set | None = None):
    """(day, anchor Saturday) pairs. Relabel kinds (tue / wed / thu) keep ordinary days only: not a NYSE holiday and not in
    `excl` (the CPI / NFP / FOMC days: HOLOPT's ordinary-day definition)."""
    sats = saturdays(start - timedelta(days=7), end + timedelta(days=7))
    off = {"sat": 0, "sun": 1, "fri": -1, "tue": -4, "wed": -3, "thu": -2}[kind]
    out = []
    for s in sats:
        a = s + timedelta(days=off)
        if not (start <= a <= end):
            continue
        if kind in ("tue", "wed", "thu") and ((hol and a in hol) or (excl and a in excl)):
            continue                                   # relabel worlds use ordinary midweek days only
        out.append((a, s))
    return out


def cells(ev: list[dict], segs=C.IS_SEGS) -> dict:
    out = {}
    for s in segs:
        e = sorted((x for x in ev if x["seg"] == s), key=lambda r: r["date"])
        out[s] = {"dates": [x["date"] for x in e], "t": np.array([x["t"] for x in e]), "x": np.array([x["x"] for x in e]) if e and "x" in e[0] else None}
    return out


# ============================================================================ bootstrap pieces
def mbb_idx(n: int, block: int, reps: int, rng, n_out: int | None = None) -> np.ndarray:
    """(reps, n_out) indices into a series of length n from a moving-block bootstrap (circular blocks); n_out defaults to n."""
    n_out = n if n_out is None else n_out
    b = max(1, min(block, n))
    nb = int(np.ceil(n_out / b))
    st = rng.integers(0, n, size=(reps, nb))
    idx = (st[:, :, None] + np.arange(b)[None, None, :]) % n
    return idx.reshape(reps, nb * b)[:, :n_out]


def mbb_means(x: np.ndarray, block: int, reps: int, rng) -> np.ndarray:
    return x[mbb_idx(len(x), block, reps, rng)].mean(1)


def level_lines(x: np.ndarray, rng, tue: np.ndarray | None = None, reps: int = C.N_BOOT) -> dict:
    """Null lines for the mean of x (centred families; see module doc). tue: real ordinary-Tuesday lev of the same cell."""
    n = len(x)
    xc = x - x.mean()
    A = mbb_means(xc, C.BLOCK_LEVEL, reps, rng)
    nb = max(2, int(np.ceil(n / C.BLOCK_LEVEL)))
    se = float(np.std(A, ddof=1))
    tq = float(SS.t.ppf(0.95, nb - 1))
    W = mbb_means(xc, C.BLOCK_TREND, reps, rng)
    fam = {"A": (float(np.quantile(A, 0.05)), float(np.quantile(A, 0.95))), "S": (-tq * se, tq * se),
           "W": (float(np.quantile(W, 0.05)), float(np.quantile(W, 0.95)))}
    draws = {"A": A, "W": W}
    if tue is not None and len(tue) >= C.MIN_CELL:
        tc = tue - tue.mean()
        B = tc[mbb_idx(len(tc), C.BLOCK_LEVEL, reps, rng, n_out=n)].mean(1)   # n values in 4-week blocks of real Tuesdays
        fam["B"] = (float(np.quantile(B, 0.05)), float(np.quantile(B, 0.95)))
        draws["B"] = B
    lo = min(v[0] for v in fam.values())
    hi = max(v[1] for v in fam.values())
    return {"n": n, "se_block": se, "t_q95": tq, "families": fam, "lo": lo, "hi": hi, "_draws": draws}


def pooled_lines(per: dict, weights: dict) -> dict:
    """Pooled (weighted) lines from per-cell draws (independent across cells); S from the combined se."""
    fams = set.intersection(*[set(v["_draws"]) for v in per.values()])
    out = {}
    W = sum(weights.values())
    for f in sorted(fams):
        d = sum(weights[s] / W * per[s]["_draws"][f] for s in per)
        out[f] = (float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95)))
    se = float(np.sqrt(sum((weights[s] / W) ** 2 * per[s]["se_block"] ** 2 for s in per)))
    out["S"] = (-1.645 * se, 1.645 * se)
    return {"families": out, "lo": min(v[0] for v in out.values()), "hi": max(v[1] for v in out.values()), "se": se}


def strip(d):
    """Drop the draws before saving."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k != "_draws"}
    return d


# ============================================================================ level rule (MEC-IEV-WKND)
def wknd_rule(means: dict, n: dict, lines: dict, pooled_mean: float, pooled: dict, segs=C.IS_SEGS) -> dict:
    all_eval = all(n.get(s, 0) >= C.MIN_CELL for s in segs)
    cell_pass = {s: bool(n.get(s, 0) >= C.MIN_CELL and means[s] < 0 and means[s] < lines[s]["lo"]) for s in segs}
    passed = bool(all_eval and all(cell_pass.values()))
    contra = bool(pooled_mean > pooled["hi"])
    return {"pass": passed, "contra": contra, "cell_pass": cell_pass, "all_evaluable": all_eval,
            "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


# ============================================================================ trend (MEC-IEV-WKTREND)
def slopes(t: np.ndarray, X: np.ndarray) -> np.ndarray:
    tc = t - t.mean()
    return (X - X.mean(-1, keepdims=True)) @ tc / float(tc @ tc)


def hac_t(t: np.ndarray, X: np.ndarray, lag: int = 4) -> np.ndarray:
    X = np.atleast_2d(X)
    tc = t - t.mean()
    sxx = float(tc @ tc)
    b = (X - X.mean(1, keepdims=True)) @ tc / sxx
    e = X - X.mean(1, keepdims=True) - b[:, None] * tc[None, :]
    u = e * tc[None, :]
    S = (u * u).sum(1)
    for ll in range(1, lag + 1):
        S = S + 2 * (1 - ll / (lag + 1)) * (u[:, ll:] * u[:, :-ll]).sum(1)
    return b / np.sqrt(np.maximum(S, 1e-300) / sxx ** 2)


def block_ids(dates: list[date], block: int = C.BLOCK_TREND, start: date = date(2020, 1, 4)) -> np.ndarray:
    return np.array([((d - start).days // 7) // block for d in dates])


def perm_index(bid: np.ndarray, reps: int, rng) -> np.ndarray:
    """(reps, n): contents of the 13-week blocks in a random block order, laid onto the real time positions."""
    ub = np.unique(bid)
    members = [np.flatnonzero(bid == b) for b in ub]
    n = len(bid)
    out = np.empty((reps, n), int)
    for r in range(reps):
        o = rng.permutation(len(ub))
        out[r] = np.concatenate([members[i] for i in o])[:n]
    return out


def trend_worlds(cellmap: dict, reps: int, rng, segs=C.IS_SEGS, block: int = C.BLOCK_TREND) -> np.ndarray:
    """Planted-zero-trend worlds: per period the demeaned values resampled in 13-week blocks (reps, N) at the real times."""
    parts = []
    for s in segs:
        x = cellmap[s]["x"]
        xc = x - x.mean()
        parts.append(xc[mbb_idx(len(xc), block, reps, rng)])
    return np.concatenate(parts, axis=1)


def trend_lines(t: np.ndarray, x: np.ndarray, dates: list[date], cellmap: dict, rng, reps: int = C.N_PERM,
                segs=C.IS_SEGS) -> dict:
    pi = perm_index(block_ids(dates), reps, rng)
    XP = x[pi]
    bP, tP = slopes(t, XP), hac_t(t, XP)
    XW = trend_worlds(cellmap, reps, rng, segs)
    bW, tW = slopes(t, XW), hac_t(t, XW)
    q = lambda a: (float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95)))  # noqa: E731
    fam = {"P_slope": q(bP), "W_slope": q(bW), "T_t": q(tP), "WT_t": q(tW)}
    return {"families": fam, "slope_lo": min(fam["P_slope"][0], fam["W_slope"][0]), "slope_hi": max(fam["P_slope"][1], fam["W_slope"][1]),
            "t_lo": min(fam["T_t"][0], fam["WT_t"][0]), "t_hi": max(fam["T_t"][1], fam["WT_t"][1]),
            "_draws": {"bP": bP, "tP": tP, "bW": bW, "tW": tW}}


def trend_rule(b: float, tt: float, era_diff: float, lines: dict) -> dict:
    passed = bool(b < 0 and b < lines["slope_lo"] and tt < lines["t_lo"] and era_diff < 0)
    contra = bool(b > lines["slope_hi"] and tt > lines["t_hi"])
    return {"pass": passed, "contra": contra, "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def trend_rates(t: np.ndarray, XW: np.ndarray, lines: dict, era_idx: tuple[np.ndarray, np.ndarray], beta: float = 0.0) -> dict:
    """Pass / contradiction rates of trend_rule with fixed lines on worlds XW (+ a planted slope beta per year)."""
    X = XW + beta * (t - t.mean())[None, :]
    b, tt = slopes(t, X), hac_t(t, X)
    e1, e3 = era_idx
    ed = X[:, e3].mean(1) - X[:, e1].mean(1)
    p = (b < 0) & (b < lines["slope_lo"]) & (tt < lines["t_lo"]) & (ed < 0)
    c = (b > lines["slope_hi"]) & (tt > lines["t_hi"])
    return {"pass_rate": float(p.mean()), "contra_rate": float(c.mean()), "reps": int(len(b))}


def single_family_sizes(t: np.ndarray, XW: np.ndarray, lines: dict) -> dict:
    """Size of each naive single-family slope / t rule on the planted-zero worlds (disclosure)."""
    b, tt = slopes(t, XW), hac_t(t, XW)
    f = lines["families"]
    return {"P_slope_lo": float(np.mean(b < f["P_slope"][0])), "P_slope_hi": float(np.mean(b > f["P_slope"][1])),
            "T_t_lo": float(np.mean(tt < f["T_t"][0])), "T_t_hi": float(np.mean(tt > f["T_t"][1])),
            "W_slope_lo": float(np.mean(b < f["W_slope"][0])), "naive_ols_t_lo_1.645": float(np.mean(_ols_t(t, XW) < -1.645)),
            "hac_t_lo_1.645": float(np.mean(tt < -1.645))}


def _ols_t(t: np.ndarray, X: np.ndarray) -> np.ndarray:
    tc = t - t.mean()
    sxx = float(tc @ tc)
    b = (X - X.mean(1, keepdims=True)) @ tc / sxx
    e = X - X.mean(1, keepdims=True) - b[:, None] * tc[None, :]
    s2 = (e * e).sum(1) / (X.shape[1] - 2)
    return b / np.sqrt(s2 / sxx)


# ============================================================================ holiday vs Saturday (MEC-IEV-HOLWK)
def cluster_boot(days: list[date], xs: np.ndarray, reps: int, rng) -> np.ndarray:
    """Cluster bootstrap of a cell mean (HOLOPT's 10-day holiday clusters), centred."""
    from ai_trader.research.holopt import stats as HS

    pos = {d: i for i, d in enumerate(days)}
    cl = HS.clusters(days)
    sums = np.array([sum(xs[pos[d]] for d in c) for c in cl])
    sz = np.array([len(c) for c in cl], float)
    idx = rng.integers(0, len(cl), size=(reps, len(cl)))
    m = sums[idx].sum(1) / sz[idx].sum(1)
    return m - xs.mean()


def holwk_lines(hol_boot: dict, hol_pl: dict, sat_A: dict, sat_W: dict, w: dict, n_clusters: int) -> dict:
    """hol_boot / hol_pl / sat_A / sat_W: per-cell centred draws (equal reps); w: holiday counts per cell."""
    W = sum(w.values())
    comb = lambda H, Sd: sum(w[s] / W * (H[s] - Sd[s]) for s in w)  # noqa: E731
    A = comb(hol_boot, sat_A)
    PL = comb(hol_pl, sat_A)
    WW = comb(hol_pl, sat_W)
    se = float(np.std(A, ddof=1))
    tq = float(SS.t.ppf(0.95, max(n_clusters - 1, 1)))
    q = lambda a: (float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95)))  # noqa: E731
    fam = {"A": q(A), "PL": q(PL), "W": q(WW), "S": (-tq * se, tq * se)}
    return {"families": fam, "lo": min(v[0] for v in fam.values()), "hi": max(v[1] for v in fam.values()), "se": se,
            "t_q95": tq, "_draws": {"A": A, "PL": PL, "W": WW}}


def holwk_rule(delta: float, n_hol: dict, n_sat: dict, lines: dict, segs=C.IS_SEGS) -> dict:
    all_eval = all(n_hol.get(s, 0) >= C.MIN_CELL and n_sat.get(s, 0) >= C.MIN_CELL for s in segs)
    passed = bool(all_eval and delta > 0 and delta > lines["hi"])
    contra = bool(delta < lines["lo"])
    return {"pass": passed, "contra": contra, "all_evaluable": all_eval,
            "verdict": "supports" if passed else "contradicts" if contra else "inconclusive"}


def two_part(is_pass: bool, is_contra: bool, ho_pass: bool, ho_fail: bool) -> tuple[str, str]:
    va = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vb = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_fail else "inconclusive")
    return va, vb


def p_low(null: np.ndarray, est: float) -> float:
    return float((1 + np.sum(null <= est)) / (len(null) + 1))


def p_high(null: np.ndarray, est: float) -> float:
    return float((1 + np.sum(null >= est)) / (len(null) + 1))
