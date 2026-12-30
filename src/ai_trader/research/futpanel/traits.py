"""TRT-FUTRV-HL (pair reversion speed as a trait) and REP-SIGBIAS-FUT (SIGAUD's bias statistic with the V11 sigma).

TRT-FUTRV-HL. Units: within-class pairs (trendsr classes) of TRENDSR's 46 V11 markets. Level x = LI_A - LI_B on the
pair's common sessions, LI = the roll-adjusted log index (cumulative log(1 + r_cc)); per window: OLS dx_t = a + phi
x_{t-1} + e, reversion speed kappa = -ln(1 + phi) (monotone in the half-life ln 2 / kappa; ranks equal those of -HL, and
phi >= 0 keeps a finite rank). Controls per window: the correlation of the legs' daily log index changes and ln sd(dx).
Statistic: Spearman of the two windows' OLS residuals of kappa on [1, controls]; market-block bootstrap (markets drawn with
replacement, pair (i, j) entering c_i x c_j times; residuals refitted per draw); Fisher companion at n pairs (naive: pairs
share legs). IS supports iff partial >= 0.3 and bootstrap p10 > 0.1; IS contradicts iff bootstrap p95 < 0.1. HO / later:
supports iff partial > 0 and decisive p = max(bootstrap P*(<= 0), Fisher p) < 0.05; contradicts iff bootstrap p95 < 0
and Fisher ub95 < 0.

REP-SIGBIAS-FUT. House forecast = the V11 engine's instrument sigma (fastv11 Pre.sigma, annualised USD per contract incl.
FX). Origin t (a market's own bar session): F_t = 20 sigma_t^2 / 252; RV_t = FX_t^2 x sum_{s=t+1..t+20} (ret_s raw_{s-1}
mult)^2 (the realised dollar variance per contract of the next 20 own sessions, Panama, roll gaps removed); origins whose
window ends inside the window. b = mean ln(RV / F + 0.01) (SIGAUD's statistic), b_level = ln(sum RV / sum F) (Jensen-free
arm). Controls: mean ln of the relative daily sigma (sigma / (raw mult FX sqrt 252)) and group dummies. Test:
trendhs.common.halves_test (market and class-block bootstraps, permutation, Fisher); rule in every segment: supports iff
partial >= 0.3 and lb90 (the smaller bootstrap p10 of the partial) > 0.1; contradicts iff the larger bootstrap p95 of the
partial < 0.1.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import common as C


# ============================================================================ TRT-FUTRV-HL
def log_indices(frames: dict, raw: bool = False) -> dict:
    out = {}
    for c, f in frames.items():
        if raw:
            out[c] = np.log(f["close"].astype(float))
        else:
            out[c] = np.log1p(f["r_cc"].astype(float).clip(lower=-0.95)).cumsum()
    return out


def within_class_pairs(names: list, cls: dict) -> list[tuple[str, str]]:
    ns = sorted(names)
    return [(a, b) for i, a in enumerate(ns) for b in ns[i + 1:] if cls[a] == cls[b]]


def hl_window(la: pd.Series, lb: pd.Series, lo: str, hi: str) -> dict:
    idx = la.index.intersection(lb.index)
    a, b = la.reindex(idx), lb.reindex(idx)
    m = (idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))
    a, b = a[m].to_numpy(float), b[m].to_numpy(float)
    n = len(a)
    if n < 30:
        return {"n": n, "kappa": None, "corr": None, "lnvol": None}
    x = a - b
    dx, xl = np.diff(x), x[:-1]
    A = np.column_stack([np.ones(len(dx)), xl])
    coef, *_ = np.linalg.lstsq(A, dx, rcond=None)
    phi = coef[1]
    kappa = -math.log(1 + phi) if 1 + phi > 0 else None
    da, db = np.diff(a), np.diff(b)
    corr = float(np.corrcoef(da, db)[0, 1]) if np.std(da) > 0 and np.std(db) > 0 else None
    sd = float(np.std(dx, ddof=1))
    return {"n": n, "kappa": kappa, "phi": float(phi), "corr": corr, "lnvol": math.log(sd) if sd > 0 else None,
            "half_life": math.log(2) / kappa if kappa and kappa > 0 else None}


def hl_table(LI: dict, pairs: list, windows: dict) -> dict:
    return {f"{a}|{b}": {w: hl_window(LI[a], LI[b], lo, hi) for w, (lo, hi) in windows.items()} for a, b in pairs}


def hl_units(tab: dict, w1: str, w2: str, min_n: int) -> list[str]:
    out = []
    for k, v in tab.items():
        ok = all(v[w]["n"] >= min_n and all(v[w].get(f) is not None and np.isfinite(v[w][f]) for f in ("kappa", "corr", "lnvol")) for w in (w1, w2))
        if ok:
            out.append(k)
    return sorted(out)


def hl_arrays(tab: dict, units: list, w: str) -> tuple[np.ndarray, np.ndarray]:
    k = np.array([tab[u][w]["kappa"] for u in units], float)
    X = np.array([[tab[u][w]["corr"], tab[u][w]["lnvol"]] for u in units], float)
    return k, X


def pair_test(k1, k2, X1, X2, units: list, reps: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    from ai_trader.research.trendhs import common as TH

    k1, k2, X1, X2 = (np.asarray(v, float) for v in (k1, k2, X1, X2))
    n = len(k1)
    kc = X1.shape[1]
    out = {"n": n, "k": kc}
    if n < C.MIN_UNITS:
        return out | {"partial": None, "rho": None}
    rho = TH.spearman(k1, k2)
    par = TH.spearman(TH.resid(k1, X1), TH.resid(k2, X2))
    legs = [u.split("|") for u in units]
    mk = sorted({x for p in legs for x in p})
    pos = {m: i for i, m in enumerate(mk)}
    ia = np.array([pos[a] for a, _ in legs])
    ib = np.array([pos[b] for _, b in legs])
    rng = np.random.default_rng(seed)
    br, bp = np.empty(reps), np.empty(reps)
    for r in range(reps):
        cnt = np.bincount(rng.integers(0, len(mk), len(mk)), minlength=len(mk))
        w = cnt[ia] * cnt[ib]
        ix = np.repeat(np.arange(n), w)
        if len(np.unique(ix)) < kc + 4:
            br[r] = bp[r] = np.nan
            continue
        br[r] = TH.spearman(k1[ix], k2[ix])
        bp[r] = TH.spearman(TH.resid(k1[ix], X1[ix]), TH.resid(k2[ix], X2[ix]))
    fi = TH.fisher(par, n, kc, C.PART_BAR)
    return out | {"rho": rho, "partial": par, "n_markets": len(mk), "boot_rho": C.boot_p_le0(br), "boot_partial": C.boot_p_le0(bp), "fisher_partial": fi}


def hl_is_rule(t: dict) -> dict:
    if t.get("partial") is None or not np.isfinite(t["partial"]):
        return {"pass": False, "contra": False, "verdict": "inconclusive", "enough": False}
    b = t["boot_partial"]
    ok = bool(t["partial"] >= C.PART_BAR and b["p10"] is not None and b["p10"] > C.LB_BAR)
    contra = bool(b["p95"] is not None and b["p95"] < C.CONTRA_BAR)
    dec = C.pmax(b["p_le_0"], t["fisher_partial"].get("p_pos"))
    return {"pass": ok, "contra": contra and not ok, "verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "enough": True,
            "lb90": b["p10"], "ub95": b["p95"], "decisive_p": dec, "decisive_p_analytic": t["fisher_partial"].get("p_pos")}


def hl_new_rule(t: dict) -> dict:
    if t.get("partial") is None or not np.isfinite(t["partial"]):
        return {"pass": False, "contra": False, "verdict": "inconclusive", "enough": False}
    b, fi = t["boot_partial"], t["fisher_partial"]
    dec = C.pmax(b["p_le_0"], fi.get("p_pos"))
    ok = bool(t["partial"] > 0 and dec is not None and dec < C.LEVEL)
    contra = bool(b["p95"] is not None and b["p95"] < 0 and fi.get("ub95") is not None and fi["ub95"] < 0)
    return {"pass": ok, "contra": contra, "verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "enough": True,
            "decisive_p": dec, "decisive_p_analytic": fi.get("p_pos"), "ub95": b["p95"]}


# ============================================================================ REP-SIGBIAS-FUT
def sig_origins(pre, k: int) -> dict:
    """Per market k on its own bar rows: dates, F, RV (NaN where the window is incomplete), relative daily sigma."""
    b = np.flatnonzero(pre.has_bar[:, k])
    sig = pre.sigma[b, k]
    r = pre.ret[b, k]
    c = pre.raw[b, k]
    fx = pre.fx[b, k]
    mult = float(pre.mult[k])
    D = np.full(len(b), np.nan)
    D[1:] = r[1:] * c[:-1] * mult
    n = len(b)
    RV = np.full(n, np.nan)
    if n > C.H:
        D2 = D * D
        ok = np.isfinite(D2)
        cs = np.r_[0.0, np.cumsum(np.where(ok, D2, 0.0))]
        cn = np.r_[0, np.cumsum(ok)]
        s = cs[C.H + 1:] - cs[1:-C.H]          # sum over s = t+1 .. t+H for t = 0 .. n-H-1
        cnt = cn[C.H + 1:] - cn[1:-C.H]
        RV[:n - C.H] = np.where(cnt == C.H, s, np.nan) * fx[:n - C.H] ** 2
    F = C.H * sig ** 2 / C.PPY
    rel = sig / (c * mult * fx * math.sqrt(C.PPY))
    return {"dates": pre.dates[b], "F": F, "RV": RV, "rel": rel}


def sig_window(o: dict, lo: str, hi: str) -> dict:
    d = o["dates"]
    n = len(d)
    end = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    end[:n - C.H] = d.values[C.H:]
    m = (d.values >= np.datetime64(lo)) & (end <= np.datetime64(hi)) & ~np.isnat(end)
    m &= np.isfinite(o["F"]) & (o["F"] > 0) & np.isfinite(o["RV"]) & np.isfinite(o["rel"]) & (o["rel"] > 0)
    k = int(m.sum())
    if k == 0:
        return {"n": 0, "b": None, "b_level": None, "lsig": None}
    F, RV = o["F"][m], o["RV"][m]
    return {"n": k, "b": float(np.mean(np.log(RV / F + C.SIG_FLOOR))), "b_level": float(math.log(RV.sum() / F.sum())),
            "lsig": float(np.mean(np.log(o["rel"][m])))}


def sig_table(pre, windows: dict) -> dict:
    out = {}
    for k, n in enumerate(pre.names):
        o = sig_origins(pre, k)
        out[n] = {w: sig_window(o, lo, hi) for w, (lo, hi) in windows.items()}
    return out


def sig_units(tab: dict, w1: str, w2: str, min_n: int) -> list[str]:
    return sorted(n for n, v in tab.items() if all(v[w]["n"] >= min_n and v[w]["b"] is not None for w in (w1, w2)))


def sig_test(tab: dict, units: list, groups: dict, w1: str, w2: str, stat: str = "b", seed: int = C.SEED) -> dict:
    from ai_trader.research.trendhs import common as TH

    if len(units) < C.MIN_UNITS:
        return {"n": len(units), "rho": None, "partial": None}
    g = np.array([groups[u] for u in units])
    Dm = TH.dummies(g)
    s1 = np.array([tab[u][w1][stat] for u in units], float)
    s2 = np.array([tab[u][w2][stat] for u in units], float)
    X1 = np.column_stack([Dm, [tab[u][w1]["lsig"] for u in units]])
    X2 = np.column_stack([Dm, [tab[u][w2]["lsig"] for u in units]])
    return TH.halves_test(s1, s2, X1, X2, g, seed=seed)


def sig_rule(t: dict) -> dict:
    if t.get("partial") is None or not np.isfinite(t["partial"]) or t["n"] < C.MIN_UNITS:
        return {"pass": False, "contra": False, "verdict": "inconclusive", "enough": False}

    def g(key, f):
        v = t.get(key, {}).get(f)
        return v if v is not None else float("nan")

    lb = min(g("boot_market_partial", "p10"), g("boot_class_partial", "p10"))
    ub = max(g("boot_market_partial", "p95"), g("boot_class_partial", "p95"))
    ok = bool(t["partial"] >= C.PART_BAR and lb > C.LB_BAR)
    contra = bool(np.isfinite(ub) and ub < C.CONTRA_BAR)
    dec = C.pmax(g("boot_market_partial", "p_le_0"), g("boot_class_partial", "p_le_0"), t["fisher_partial"].get("p_pos"))
    return {"pass": ok, "contra": contra and not ok, "verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "enough": True,
            "lb90": lb, "ub95": ub, "decisive_p": dec, "decisive_p_analytic": t["fisher_partial"].get("p_pos")}
