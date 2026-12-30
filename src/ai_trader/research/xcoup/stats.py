"""XCOUP / CRYSTATE statistics (frozen at the premise commit; unit-tested in tests/test_xcoup.py and tests/test_crystate.py).

XCOUP (CRYUP's calibrated asymmetry form, conditioned on the TradFi side)
  score(day) = 1(z_B s c >= 1) - 1(z_B s c <= -1), s = the day's signed shock (+1 for a one-sided id), c = the id's direction.
  D = mean score over the shock days (MEC-RATESHOCK-CRY / MEC-DXYSHOCK-CRY: P(z_B <= -1) - P(z_B >= +1); MEC-GOLDSTRESS-CRY:
  P(sign-matched tail) - P(opposite tail)).
  Episode-cluster bootstrap: shock days within 3 calendar days form one episode; episodes resampled (B draws).
  Shift null: the signed shock vector is rolled circularly by every offset in [30, n - 30] over the segment's design days; the
  pseudo shock days are rolled shocks that land on ordinary days (|z_F| < 1.5: neither the id's shocks nor the opposite side's);
  each carries the rolled sign; D over each pseudo set (>= 5 days).
  Cell rule: pass iff D > 0, episode lb90 > 0 and D > the shift null's q95; contra iff episode ub90 < the shift null's median
  (premise amendment: BTC's drift centres the no-link null at -0.02 .. -0.04, so 'ub90 < 0' contradicted 6-8 % of no-link
  pseudo sets; the median is the ordinary-day baseline).
CRYSTATE
  On BTC up-stress days of era e: D_up(state) = (#QQQ up - #QQQ down) / n over the state's days; Delta_e = D_up(high) - D_up(low).
  Pooled Delta = sum_e w_e Delta_e / sum_e w_e over the verdict eras, w_e = n_high n_low / (n_high + n_low).
  Bootstrap: episodes (up-stress days within 3 calendar days) resampled within each era, B draws; the pooled Delta per draw.
  Ordinary-day shift null (the parent's calibration): within each era the up-stress flags are rolled circularly by a common
  offset index (each era its own offset in [30, n - 30], paired by rank of the offset grid) onto ordinary days (neither up- nor
  down-stress), keeping the landing days' own states; the pooled Delta of each pseudo set.
  Rule: pass iff Delta > 0, lb90 > 0 and Delta > the null's q95; contra iff ub90 < the null's median (premise amendments: the
  parent's calibrated form; the median replaces 0 in the contradiction clause, as XCOUP's).
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.cryeq import stats as SQ

from . import common as C

boot_d = SQ.boot_d          # cluster bootstrap of (sum a - sum b) / n


def score_ab(zb: np.ndarray, s: np.ndarray, c: int, k: float = C.K_TAIL) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(zb, float) * np.asarray(s, float) * c
    return x >= k, x <= -k


def d_of(zb, s, c) -> float:
    a, b = score_ab(zb, s, c)
    n = len(a)
    return float((a.sum() - b.sum()) / n) if n else float("nan")


def shift_null(zb: np.ndarray, s: np.ndarray, excl: np.ndarray, c: int, min_shift: int = C.SHIFT_MIN, min_n: int = C.MIN_PSEUDO) -> np.ndarray:
    zb, s, excl = np.asarray(zb, float), np.asarray(s, np.int64), np.asarray(excl, bool)
    n = len(s)
    ordinary = (s == 0) & ~excl
    out = []
    for k in range(min_shift, n - min_shift + 1):
        sr = np.roll(s, k)
        g = (sr != 0) & ordinary
        if int(g.sum()) >= min_n:
            out.append(d_of(zb[g], sr[g], c))
    return np.array(out)


def shift_sets(s: np.ndarray, excl: np.ndarray, min_shift: int = C.SHIFT_MIN, min_n: int = C.MIN_PSEUDO) -> list[tuple[np.ndarray, np.ndarray]]:
    s, excl = np.asarray(s, np.int64), np.asarray(excl, bool)
    n = len(s)
    ordinary = (s == 0) & ~excl
    out = []
    for k in range(min_shift, n - min_shift + 1):
        sr = np.roll(s, k)
        g = (sr != 0) & ordinary
        if int(g.sum()) >= min_n:
            out.append((g, sr))
    return out


def rule(d: float, lb90: float, ub90: float, q95: float, q50: float = 0.0) -> tuple[bool, bool]:
    ok = bool(np.isfinite(d) and d > 0 and np.isfinite(lb90) and lb90 > 0 and np.isfinite(q95) and d > q95)
    return ok, bool(np.isfinite(ub90) and np.isfinite(q50) and ub90 < q50)


def _q(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, float)
    return float(np.nanquantile(x, q)) if np.isfinite(x).any() else float("nan")


def cell(days: list[str], zb: np.ndarray, s: np.ndarray, excl: np.ndarray, c: int, seed: int, B: int = C.N_BOOT, with_null: bool = True) -> dict:
    zb, s, excl = np.asarray(zb, float), np.asarray(s, np.int64), np.asarray(excl, bool)
    f = s != 0
    n = int(f.sum())
    if n == 0:
        return {"n_days": len(days), "n_shock": 0, "pass": False, "contra": False}
    sd = [d for d, x in zip(days, f, strict=True) if x]
    ep = C.episodes(sd)
    a, b = score_ab(zb[f], s[f], c)
    d = float((a.sum() - b.sum()) / n)
    bt = boot_d(a, b, ep, B, seed)
    btd = boot_d(a, b, np.arange(n), B, seed + 1)
    lb, ub = _q(bt, 0.05), _q(bt, 0.95)
    out = {"n_days": len(days), "n_shock": n, "episodes": int(ep.max() + 1), "n_a": int(a.sum()), "n_b": int(b.sum()), "D": d,
           "lb90": lb, "ub90": ub, "lb90_day": _q(btd, 0.05), "ub90_day": _q(btd, 0.95), "p_boot": float(np.mean(bt <= 0))}
    o = (s == 0) & ~excl
    if c == -1 or (s[f] > 0).all():
        oa, ob = score_ab(zb[o], np.ones(int(o.sum())), c)
        out["D_ordinary_same_direction"] = float((oa.sum() - ob.sum()) / max(int(o.sum()), 1))
    out["tail_rate_shock_days"] = float((np.abs(zb[f]) >= C.K_TAIL).mean())
    out["tail_rate_ordinary_days"] = float((np.abs(zb[o]) >= C.K_TAIL).mean()) if o.any() else None
    if with_null:
        nul = shift_null(zb, s, excl, c)
        q95 = float(np.quantile(nul, 0.95)) if len(nul) else float("nan")
        q50 = float(np.quantile(nul, 0.5)) if len(nul) else float("nan")
        out.update({"null_n": len(nul), "null_q05": float(np.quantile(nul, 0.05)) if len(nul) else None,
                    "null_q50": q50 if len(nul) else None, "null_q95": q95,
                    "p_shift": float((np.sum(nul >= d) + 1) / (len(nul) + 1)) if len(nul) else None})
        ok, contra = rule(d, lb, ub, q95, q50)
    else:
        ok, contra = False, bool(np.isfinite(ub) and ub < 0)
    out["pass"], out["contra"] = ok, contra
    return out


def x_verdicts(cells: dict, pooled: dict) -> tuple[str, str]:
    """llm_in_sample: supports iff the pooled IS cell passes and no IS era is contradicted; contradicts iff the pooled ub90 < 0
    or an IS era's ub90 < 0; else inconclusive. clean_holdout: supports iff IS supports and HO passes; contradicts iff HO's
    ub90 < 0; else inconclusive."""
    era_contra = any(cells[e].get("contra") for e in C.IS_ERAS)
    if pooled.get("pass") and not era_contra:
        v_is = "supports"
    elif pooled.get("contra") or era_contra:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    ho = cells.get("HO", {})
    v_ho = "supports" if (v_is == "supports" and ho.get("pass")) else ("contradicts" if ho.get("contra") else "inconclusive")
    return v_is, v_ho


# ============================================================================ CRYSTATE
def d_up(up: np.ndarray, dn: np.ndarray) -> float:
    n = len(up)
    return float((np.sum(up) - np.sum(dn)) / n) if n else float("nan")


def era_delta(up: np.ndarray, dn: np.ndarray, hi: np.ndarray) -> tuple[float, int, int]:
    up, dn, hi = np.asarray(up, bool), np.asarray(dn, bool), np.asarray(hi, bool)
    nh, nl = int(hi.sum()), int((~hi).sum())
    if nh == 0 or nl == 0:
        return float("nan"), nh, nl
    return d_up(up[hi], dn[hi]) - d_up(up[~hi], dn[~hi]), nh, nl


def pooled_delta(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    num = den = 0.0
    for up, dn, hi in parts:
        dlt, nh, nl = era_delta(up, dn, hi)
        if nh and nl:
            w = nh * nl / (nh + nl)
            num += w * dlt
            den += w
    return float(num / den) if den > 0 else float("nan")


def boot_delta(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], B: int, seed: int) -> np.ndarray:
    """parts: (up, dn, hi, ep) per era over its up-stress days; episodes resampled within each era."""
    rng = np.random.default_rng(seed)
    num = np.zeros(B)
    den = np.zeros(B)
    for up, dn, hi, ep in parts:
        up, dn, hi = np.asarray(up, float), np.asarray(dn, float), np.asarray(hi, bool)
        ep = np.unique(np.asarray(ep), return_inverse=True)[1]
        k = int(ep.max()) + 1 if len(ep) else 0
        if k < 2:
            continue
        sh, mh, sl, ml = (np.zeros(k) for _ in range(4))
        np.add.at(sh, ep[hi], up[hi] - dn[hi])
        np.add.at(mh, ep[hi], 1.0)
        np.add.at(sl, ep[~hi], up[~hi] - dn[~hi])
        np.add.at(ml, ep[~hi], 1.0)
        cnt = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(float)
        nh, nl = cnt @ mh, cnt @ ml
        ok = (nh > 0) & (nl > 0)
        dh = np.where(ok, (cnt @ sh) / np.where(nh > 0, nh, 1.0), 0.0)
        dl = np.where(ok, (cnt @ sl) / np.where(nl > 0, nl, 1.0), 0.0)
        w = np.where(ok, nh * nl / np.where(ok, nh + nl, 1.0), 0.0)
        num += w * (dh - dl)
        den += w
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def state_shift_null(eras: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], min_shift: int = C.SHIFT_MIN,
                     n_grid: int = 400, min_n: int = C.MIN_PSEUDO) -> np.ndarray:
    """eras: (f, excl, up, dn, hi) over all paired days of the era. For grid point j each era's flags are rolled by its own offset
    k_e(j) (an even grid over [30, n_e - 30]) onto ordinary days; pooled Delta of the pseudo sets (eras with both states >= 1)."""
    out = []
    for j in range(n_grid):
        parts = []
        for f, excl, up, dn, hi in eras:
            n = len(f)
            ks = np.linspace(min_shift, n - min_shift, n_grid).astype(int)
            g = np.roll(f, int(ks[j])) & ~f & ~excl
            if int(g.sum()) >= min_n:
                parts.append((up[g], dn[g], hi[g]))
        out.append(pooled_delta(parts) if parts else np.nan)
    return np.array(out)


def state_rule(delta: float, lb90: float, ub90: float, q95: float, q50: float = 0.0) -> tuple[bool, bool]:
    ok = bool(np.isfinite(delta) and delta > 0 and np.isfinite(lb90) and lb90 > 0 and np.isfinite(q95) and delta > q95)
    return ok, bool(np.isfinite(ub90) and np.isfinite(q50) and ub90 < q50)
