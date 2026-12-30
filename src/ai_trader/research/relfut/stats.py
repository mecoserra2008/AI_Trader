"""RELFUT statistics (frozen at the premise commit).

RR = sum over pairs of S / sum over pairs of bbar (bbar = the pair's mean baseline value): a ratio of sums pooled over the id's
instruments (fomcx.stats.ratio_rule's estimator). Month-block bootstrap (the ideation's 'date-cluster bootstrap within month
blocks'): the event dates of one calendar month, with all their instruments, form one block; blocks drawn with replacement, B 2,000;
lb95 / ub95 = the 5 / 95 % quantiles; p_boot = (1 + #{RR* <= 1}) / (B + 1). GLM companion: fomcx.stats.glm (Poisson quasi-
likelihood with pair fixed effects, event-clustered sandwich SEs; a gamma GLM cannot take the zero returns these files hold
(counted in the premise); deviation fixed in the premise).
REGISTERED VERDICT RULE (calibrated, FOMCX's PS-1(d) amendment inherited): the design null draws, per event, one of its baseline
dates as a pseudo event against the pair's other baseline days (fomcx.stats.pseudo_ratio, 20,000 draws); an era passes iff RR >=
1.0 and RR > q95 of the null at RR 1.0; it fails iff RR < q05 of an independent null draw at RR 1.0; p_cal = share of the null at
or above RR. IS row (each id): supports iff every IS era passes, contradicts iff some IS era fails (fomcx.stats.eras_is); HO row:
supports iff the IS row supports and HO passes, contradicts iff HO fails (fomcx.stats.two_part).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.fomcx import stats as FS

from . import common as C


def blocks(pairs: list[dict], key=C.month_of) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per block (default: calendar month of the event): A = sum of S, B = sum of bbar."""
    ks = sorted({key(p["event"]) for p in pairs})
    pos = {k: i for i, k in enumerate(ks)}
    A, B = np.zeros(len(ks)), np.zeros(len(ks))
    for p in pairs:
        i = pos[key(p["event"])]
        A[i] += float(p["S"])
        B[i] += float(np.mean(p["b"]))
    return A, B, ks


def ratio_rule(pairs: list[dict], n_boot: int = C.N_BOOT, seed=C.SEED, with_glm: bool = True, h0: float = C.RR_H0) -> dict:
    out = {"pairs": len(pairs), "events": len({p["event"] for p in pairs}), "months": len({C.month_of(p["event"]) for p in pairs}),
           "instruments": sorted({p["inst"] for p in pairs}),
           "n_base_mean": float(np.mean([len(p["b"]) for p in pairs])) if pairs else None}
    if not pairs:
        out.update({"rr": None, "lb95": None, "ub95": None, "p_boot": 1.0, "boot_pass": False, "boot_fail": False})
        return out
    A, B, _ = blocks(pairs)
    rr = float(A.sum() / B.sum())
    d = FS.boot_ratio(A, B, n_boot, seed)
    lb, ub = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    Ae, Be, ev = blocks(pairs, key=lambda e: e)
    out.update({"rr": rr, "ln_rr": math.log(rr) if rr > 0 else None, "lb95": lb, "ub95": ub,
                "p_boot": float((1 + np.sum(d <= h0)) / (n_boot + 1)),
                "boot_pass": bool(rr > h0 and lb > h0), "boot_fail": bool(ub < h0),
                "per_event_ratio": {e: float(a / b) if b > 0 else None for e, a, b in zip(ev, Ae, Be, strict=True)}})
    if with_glm:
        g = FS.glm(pairs, h0)
        out["glm"] = {k: g.get(k) for k in ("rr", "ci90", "p_an", "se", "clusters", "error") if k in g}
    return out


def thresholds(pairs: list[dict], seed: int, reps: int = C.REPS_CAL) -> dict:
    """Calibrated thresholds from the era's own design null at RR 1.0 (pass: q95; fail: q05 of an independent draw)."""
    return FS.thresholds(FS.pseudo_ratio(pairs, C.RR_H0, reps, seed), FS.pseudo_ratio(pairs, C.RR_H0, reps, seed + 1))


def calibrated(r: dict, pairs: list[dict], seed: int, reps: int = C.REPS_CAL) -> dict:
    """Adds thr, pass, fail and p_cal (the registered rule) to a ratio_rule result."""
    thr = thresholds(pairs, seed, reps)
    r["thr"] = thr
    r["pass"], r["fail"] = FS.cal_flags(r["rr"], thr, C.RR_H0)
    d0 = FS.pseudo_ratio(pairs, C.RR_H0, reps, seed)
    r["p_cal"] = float((1 + np.sum(d0 >= r["rr"])) / (len(d0) + 1)) if r["rr"] is not None and len(d0) else 1.0
    return r


def oc(pairs: list[dict], thr: dict, effects, seed: int, reps: int = C.REPS_CAL) -> dict:
    """Operating characteristic of the calibrated rule at injected effects (pseudo events x k)."""
    out = {}
    for k in effects:
        d = FS.pseudo_ratio(pairs, k, reps, seed + 10 + int(100 * k))
        out[f"x{k}"] = {"pass": FS.power_of(d, thr, C.RR_H0), "fail": float(np.mean(d < thr["fail_q05"])),
                        "median": float(np.median(d)), "mean": float(np.mean(d))}
    return out


def null_boot_rule(pairs: list[dict], reps: int, inject: float, n_boot: int, seed) -> dict:
    """The ideation's month-block bootstrap rule (RR > 1 and lb95 > 1; fail ub95 < 1) on design-null pseudo events (reported:
    why the calibrated rule is registered)."""
    rng = np.random.default_rng(seed)
    opts = FS.pseudo_options(pairs)
    by_ev = sorted({p["event"] for p in pairs if len(p["b"]) >= 2})
    months = [C.month_of(e) for e in by_ev]
    if len(opts) != len(by_ev):
        return {"reps": 0, "note": "options / events mismatch"}
    mk = sorted(set(months))
    mpos = np.array([mk.index(m) for m in months])
    npass = nfail = 0
    for _ in range(reps):
        A = np.zeros(len(mk))
        B = np.zeros(len(mk))
        for i, o in enumerate(opts):
            j = rng.integers(0, len(o[0]))
            A[mpos[i]] += o[0][j] * inject
            B[mpos[i]] += o[1][j]
        rr = A.sum() / B.sum()
        d = FS.boot_ratio(A, B, n_boot, rng.integers(1 << 31))
        lb, ub = np.quantile(d, 0.05), np.quantile(d, 0.95)
        npass += bool(rr > C.RR_H0 and lb > C.RR_H0)
        nfail += bool(ub < C.RR_H0)
    return {"reps": reps, "inject": inject, "pass_rate": npass / reps, "fail_rate": nfail / reps}
