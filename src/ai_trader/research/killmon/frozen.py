"""KILLMON frozen statistic for AUD-KILLORD-L (frozen at registration; sha256 pins in later.PINS).

AUD-KILLORD-L  For each WS16 paper sleeve (trend_zoo_ew = spec A, trend_tsmom30 = spec B) the trades of
               agent.trend_sleeves.stream(as_of = read time) entered strictly after FORWARD_START (the stream's own
               forward flag), without a peg checker (every signal entry counted):
                 E = the first 100 trades by ENTRY order (entry_ms, symbol), judged only once all 100 have closed;
                 X = the first 100 CLOSED trades by EXIT order (exit_ms, entry_ms, symbol), the set the live mean rule reads.
               gap_s = mean R(E) - mean R(X) (R = the stream's net R, trend_sleeves.net_r); pooled gap = (gap_A + gap_B) / 2.
               Since |E| = |X|, gap_s = sum_{E\\X} R / n - sum_{X\\E} R / n: entered early but held long vs closed early but
               entered later.
               Tests (one-sided, both computed, decisive p = the larger):
                 (i)  trade-level permutation of R over (E\\X) u (X\\E) within each sleeve, sizes kept, the pooled gap
                      recomputed per draw (B 10,000, seed 20261230): p_up = (1 + #{gap* >= gap}) / (B + 1);
                 (ii) linear-combination CR1 t: gap = sum_i c_i R_i with c_i = +1 / (2n) on E\\X and -1 / (2n) on X\\E of each
                      sleeve; variance from entry-day clusters pooled over both sleeves (residuals from each group's mean),
                      G / (G - 1) correction, t with G - 1 df.
               supports iff pooled gap >= 0.15 R and decisive p_up < 0.05; contradicts iff pooled gap < 0 and the decisive
               lower p < 0.05; else inconclusive. Per-sleeve gaps and whether the live mean rule (mean < -0.30 R) fires on X
               and on E are reported.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from . import common as C


def cohorts(closed: list[dict], open_: list[dict], n: int = C.KILLORD_N) -> dict:
    """E (first n entered) and X (first n closed) of one sleeve; ready iff >= n entered and every trade of E has closed."""
    key = lambda t: (t["symbol"], int(t["entry_ms"]))  # noqa: E731
    entered = sorted([*closed, *open_], key=lambda t: (int(t["entry_ms"]), t["symbol"]))
    closed_keys = {key(t) for t in closed}
    E = entered[:n]
    ready = len(entered) >= n and all(key(t) in closed_keys for t in E)
    X = sorted(closed, key=lambda t: (int(t["exit_ms"]), int(t["entry_ms"]), t["symbol"]))[:n]
    out = {"n_entered": len(entered), "n_closed": len(closed), "n_open": len(open_), "ready": bool(ready and len(X) >= n)}
    if not out["ready"]:
        out["E_closed"] = sum(1 for t in E if key(t) in closed_keys)
        return out
    rmap = {key(t): float(t["R"]) for t in closed}
    ek, xk = [key(t) for t in E], [key(t) for t in X]
    es, xs = set(ek), set(xk)
    a = [k for k in ek if k not in xs]            # E \ X: entered early, held long
    b = [k for k in xk if k not in es]            # X \ E: closed early, entered later
    day = {key(t): int(t["entry_ms"]) // C.DAY_MS for t in closed}
    out.update({"mean_E": float(np.mean([rmap[k] for k in ek])), "mean_X": float(np.mean([rmap[k] for k in xk])),
                "n_E_minus_X": len(a), "n_X_minus_E": len(b),
                "R_A": [rmap[k] for k in a], "R_B": [rmap[k] for k in b], "day_A": [day[k] for k in a], "day_B": [day[k] for k in b],
                "E_last_exit_ms": max(int(t["exit_ms"]) for t in closed if key(t) in es), "X_last_exit_ms": int(X[-1]["exit_ms"])})
    out["gap"] = out["mean_E"] - out["mean_X"]
    out["mean_rule_fires_on_X"] = bool(out["mean_X"] < -0.30)
    out["mean_rule_fires_on_E"] = bool(out["mean_E"] < -0.30)
    return out


def gap_tests(sleeves: list[dict], n: int = C.KILLORD_N, b: int = C.KILLORD_B, seed: int = C.KILLORD_SEED) -> dict:
    """Pooled gap over ready sleeves with the permutation and the clustered-t tests (see the module docstring)."""
    k = len(sleeves)
    gap = float(np.mean([s["gap"] for s in sleeves]))
    rng = np.random.default_rng(seed)
    perm = np.zeros(b)
    for s in sleeves:
        ra, rb = np.asarray(s["R_A"], float), np.asarray(s["R_B"], float)
        pool = np.r_[ra, rb]
        na = len(ra)
        if len(pool) == 0:
            continue
        idx = np.argsort(rng.random((b, len(pool))), axis=1)
        sh = pool[idx]
        perm += (sh[:, :na].sum(axis=1) - sh[:, na:].sum(axis=1)) / n
    perm /= k
    p_up_perm = float((1 + np.sum(perm >= gap - 1e-12)) / (b + 1))
    p_lo_perm = float((1 + np.sum(perm <= gap + 1e-12)) / (b + 1))
    # linear-combination CR1 over entry-day clusters (both sleeves pooled)
    rows = []
    for s in sleeves:
        ra, rb = np.asarray(s["R_A"], float), np.asarray(s["R_B"], float)
        ma = float(ra.mean()) if len(ra) else 0.0
        mb = float(rb.mean()) if len(rb) else 0.0
        rows += [(d, (r - ma) / (k * n)) for d, r in zip(s["day_A"], ra, strict=True)]
        rows += [(d, -(r - mb) / (k * n)) for d, r in zip(s["day_B"], rb, strict=True)]
    if rows:
        days = np.array([r[0] for r in rows], np.int64)
        u = np.array([r[1] for r in rows], float)
        _, inv = np.unique(days, return_inverse=True)
        g = np.bincount(inv, weights=u)
        G = len(g)
        var = float(np.sum(g**2)) * (G / (G - 1)) if G > 1 else float("nan")
        se = math.sqrt(var) if var >= 0 else float("nan")
        if se > 0:
            t = gap / se
        elif se == 0 and gap != 0:
            t = math.copysign(math.inf, gap)        # no within-group spread: the sign decides
        else:
            t = float("nan")
        df = max(G - 1, 1)
        p_up_t = float(stats.t.sf(t, df)) if math.isfinite(t) else 1.0
        p_lo_t = float(stats.t.cdf(t, df)) if math.isfinite(t) else 1.0
    else:
        G, se, t, p_up_t, p_lo_t = 0, float("nan"), float("nan"), 1.0, 1.0
    return {"gap_pooled": gap, "perm": {"B": b, "seed": seed, "p_up": p_up_perm, "p_lo": p_lo_perm,
                                        "q05": float(np.quantile(perm, 0.05)), "q95": float(np.quantile(perm, 0.95))},
            "cr1": {"clusters": int(G), "se": se, "t": t, "p_up": p_up_t, "p_lo": p_lo_t},
            "p_up_decisive": max(p_up_perm, p_up_t), "p_lo_decisive": max(p_lo_perm, p_lo_t)}


def verdict(test: dict, margin: float = C.KILLORD_MARGIN, alpha: float = C.KILLORD_ALPHA) -> str:
    g = test["gap_pooled"]
    if g >= margin and test["p_up_decisive"] < alpha:
        return "supports"
    if g < 0 and test["p_lo_decisive"] < alpha:
        return "contradicts"
    return "inconclusive"


def pins() -> dict:
    """sha256 of every source the read depends on (checked at the read; a change refuses unless --allow-changed)."""
    import json

    from ai_trader.agent import trend_sleeves as TS

    fns = {"trend_sleeves.stream": TS.stream, "trend_sleeves.walk": TS.walk, "trend_sleeves.net_r": TS.net_r, "trend_sleeves._costs": TS._costs,
           "trend_sleeves.symbol_signals": TS.symbol_signals, "trend_sleeves.signals_from_frame": TS.signals_from_frame,
           "trend_sleeves.compute_signals": TS.compute_signals, "trend_sleeves.stop_sigma_4h": TS.stop_sigma_4h,
           "trend_sleeves._path_from_bars": TS._path_from_bars, "trend_sleeves.path_1h": TS.path_1h, "trend_sleeves.prefetch": TS.prefetch,
           "trend_sleeves.lookback_bars": TS.lookback_bars, "trend_sleeves.stop_k": TS.stop_k,
           "killmon.cohorts": cohorts, "killmon.gap_tests": gap_tests, "killmon.verdict": verdict}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    consts = {"FORWARD_START": TS.FORWARD_START.isoformat(), "WALK_START": TS.WALK_START.isoformat(), "THETA": TS.THETA, "EXIT_THR": TS.EXIT_THR,
              "STOP_K": TS.STOP_K, "UNIVERSE_L": list(TS.UNIVERSE_L), "SLEEVES": repr(TS.SLEEVES),
              "KILLORD": [C.KILLORD_N, C.KILLORD_MARGIN, C.KILLORD_ALPHA, C.KILLORD_B, C.KILLORD_SEED, list(C.KILLORD_SLEEVES),
                          C.KILLORD_READ.isoformat(), C.KILLORD_FINAL.isoformat()]}
    import hashlib

    out["constants"] = hashlib.sha256(json.dumps(consts, sort_keys=True).encode()).hexdigest()
    return out
