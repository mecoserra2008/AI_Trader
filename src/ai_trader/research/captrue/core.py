"""CAPTRUE core: the truth's entry-day bootstrap and verdict (MEC-STOPTRUTH-BYNEW), the shadow-truth cap replay and the
weekly tracking contest (OSA-STOPCAP-SHADOW).

truth_boot      q90 = numpy's default (linear) 0.9 quantile of MAE / sigma_4h among the truth walk's winners (net R > 0),
                GATEAUD's estimand; 90 % interval = q05 / q95 of the q90 over B draws resampling UTC entry days with
                replacement (all winners of a day move together).
truth_verdict   pass iff BAND[0] <= q05 and q95 <= BAND[1] (the interval inside [3.8, 4.8]); contra iff q05 > 4.8 or q95 < 3.8.
shadow_cap      cap = (n q90 + n0 4.0) / (n + n0) clipped to [3.5, 5.0], q90 of the MAE of the n shadow winners whose 6-sigma
                walk RESOLVED (exit) in [Monday - 52 weeks, Monday); n = 0 gives 4.0.
shadow_replay   stopbn.core.era_replay's loop (gateaud.cap.Stepper per symbol, Monday 00:00 UTC updates, flat restart at the
                segment start) with the shadow cap in force setting each entry's stop multiple through trend_sleeves.stop_k;
                every closed entry's shadow = gateaud.cap.truth_walk of that entry (6 sigma), used only once its exit is
                before the Monday (a shadow's exit is never before its entry's actual exit).
truth_target    STOPBN's descriptive truth (stopbn.run.cell with_truth): truth_walk of the as-coded replay's entries made from
                the segment's first mark, winners entered before the replay's last Monday; q90 = the target T. Segments
                (common.SH_SEGS): IS eras replay from their start (flat); HO continues the last IS replay and is marked from CUT.
contest         weekly marks = the replay's Mondays; err_rule = mean_w |cap_w - T|; d1 = err(shadow) - err(as-coded),
                d2 = err(shadow) - |4.0 - T|. Bootstrap B: marks by a stationary bootstrap (mean block 13 weeks) and, jointly,
                T* from the target winners resampled by entry week; per segment pass iff q95(d1) < 0 and q95(d2) < 0; contra
                iff q05(d2) > 0 (shadow worse than the pinned 4.0). Verdict on the equal-weight pools (pooled, contest_segments).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C


# ============================================================================ MEC-STOPTRUTH-BYNEW
def day_groups(entry_ms: np.ndarray) -> list[np.ndarray]:
    day = np.asarray(entry_ms, np.int64) // C.DAY
    _, inv = np.unique(day, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, cuts)


def truth_boot(mae: np.ndarray, entry_ms: np.ndarray, *, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    mae, entry_ms = np.asarray(mae, float), np.asarray(entry_ms, np.int64)
    ok = np.isfinite(mae)
    mae, entry_ms = mae[ok], entry_ms[ok]
    if len(mae) < 10:
        return {"q90": None, "n": int(len(mae)), "days": 0, "q05": None, "q50": None, "q95": None}
    g = day_groups(entry_ms)
    rng = np.random.default_rng(seed)
    qs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(g), len(g))
        qs[b] = np.quantile(mae[np.concatenate([g[k] for k in pick])], 0.9)
    return {"q90": float(np.quantile(mae, 0.9)), "n": int(len(mae)), "days": len(g), "q05": float(np.quantile(qs, 0.05)), "q50": float(np.quantile(qs, 0.5)),
            "q95": float(np.quantile(qs, 0.95)), "p_gt_band_hi": float((qs > C.BAND[1]).mean()), "p_lt_band_lo": float((qs < C.BAND[0]).mean()),
            "n_boot": n_boot, "seed": seed}


def truth_verdict(b: dict) -> dict:
    lb, ub = b.get("q05"), b.get("q95")
    if lb is None:
        return {"pass": False, "contra": False}
    return {"pass": bool(C.BAND[0] <= lb and ub <= C.BAND[1]), "contra": bool(lb > C.BAND[1] or ub < C.BAND[0])}


def truth_segments(v: dict) -> dict:
    """IS: supports iff the IS interval is inside the band; contradicts iff outside. HO: supports iff IS supports and HO passes;
    contradicts iff HO contradicts."""
    is_v = "supports" if v["IS"]["pass"] else ("contradicts" if v["IS"]["contra"] else "inconclusive")
    if v["HO"]["contra"]:
        ho_v = "contradicts"
    elif is_v == "supports" and v["HO"]["pass"]:
        ho_v = "supports"
    else:
        ho_v = "inconclusive"
    return {"llm_in_sample": is_v, "clean_holdout": ho_v}


# ============================================================================ OSA-STOPCAP-SHADOW
def shadow_cap(mae6: np.ndarray, n0: int = C.SH_N0, bounds=C.SH_BOUNDS) -> tuple[float, int]:
    x = np.asarray(mae6, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return C.PRIOR_CAP, 0
    q = float(np.quantile(x, 0.9))
    cap = (n * q + n0 * C.PRIOR_CAP) / (n + n0)
    return float(min(max(cap, bounds[0]), bounds[1])), n


def shadow_path_from(entries: list[tuple[int, int, float]], mondays: list[int], n0: int = C.SH_N0, bounds=C.SH_BOUNDS) -> list[float]:
    """Shadow cap at each Monday from (exit6_ms, net_r6 > 0 flag as 1.0/0.0, mae6) tuples (used by the simulations)."""
    if not entries:
        return [C.PRIOR_CAP] * len(mondays)
    ex = np.asarray([e[0] for e in entries], np.int64)
    win = np.asarray([e[1] for e in entries], float) > 0
    mae = np.asarray([e[2] for e in entries], float)
    out = []
    for b in mondays:
        m = win & (ex < b) & (ex >= b - C.SH_WINDOW)
        out.append(shadow_cap(mae[m], n0, bounds)[0])
    return out


def shadow_replay(st: dict, lo: int, hi: int, n0: int = C.SH_N0, bounds=C.SH_BOUNDS) -> dict:
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.gateaud import common as G

    steps = {s: GC.Stepper(s, st["data"][s], lo) for s in st["symbols"]}
    mons = G.mondays(lo, hi + 1)
    bounds_t = list(mons) + [hi]
    cache: dict[tuple[str, int], dict | None] = {}
    seen = {s: 0 for s in steps}
    path = []
    cap = C.PRIOR_CAP
    for b in bounds_t:
        k_now = stop_k(cap)
        for sp in steps.values():
            sp.advance(b, lambda _t, kk=k_now: kk)
        if b == hi and b not in mons:
            break
        for s, sp in steps.items():                      # shadows of entries closed since the last Monday
            new = sp.trades[seen[s]:]
            seen[s] = len(sp.trades)
            if new:
                tw = GC.truth_walk(st, pl.DataFrame(new), C.TRUTH_K)
                got = {int(r["entry_ms"]): r for r in tw.iter_rows(named=True)} if tw.height else {}
                for t in new:
                    cache[(s, int(t["entry_ms"]))] = got.get(int(t["entry_ms"]))
        res = [r for r in cache.values() if r is not None and r["net_r6"] > 0 and b - C.SH_WINDOW <= r["exit6_ms"] < b]
        cap, n = shadow_cap(np.asarray([r["mae6_sigma"] for r in res], float), n0, bounds)
        path.append({"monday_ms": int(b), "cap": cap, "n_shadow": n, "n_resolved_total": sum(1 for r in cache.values() if r is not None and r["exit6_ms"] < b)})
    trades = [t for sp in steps.values() for t in sp.trades]
    return {"trades": pl.DataFrame(trades) if trades else pl.DataFrame(), "path": path}


def truth_target(st: dict, rp: dict, lo: int) -> dict:
    """STOPBN's descriptive truth on the as-coded replay rp (stopbn.core.era_replay output): entries made from lo (the first
    mark), 6-sigma winners entered before the replay's last Monday."""
    from ai_trader.research.gateaud import cap as GC

    fin = rp["final"]
    if not rp["trades"].height:
        return {"T": None, "n": 0}
    tr = rp["trades"].filter(pl.col("entry_ms") >= lo)
    truth = GC.truth_walk(st, tr)
    tw = truth.filter((pl.col("entry_ms") < fin["monday_ms"]) & (pl.col("net_r6") > 0)) if truth.height else truth
    if tw.height < 10:
        return {"T": None, "n": int(tw.height)}
    return {"T": float(np.quantile(tw["mae6_sigma"].to_numpy(), 0.9)), "n": int(tw.height), "entry_ms": tw["entry_ms"].to_numpy().astype(np.int64),
            "mae6": tw["mae6_sigma"].to_numpy().astype(float)}


def stationary_idx(n: int, mean_block: int, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (circular, geometric block lengths with mean mean_block)."""
    reset = rng.random(n) < 1.0 / mean_block
    reset[0] = True
    starts = rng.integers(0, n, n)
    pos = np.flatnonzero(reset)
    bid = np.cumsum(reset) - 1
    j = np.arange(n)
    return (starts[pos][bid] + (j - pos[bid])) % n


def contest(shadow: np.ndarray, coded: np.ndarray, T: float, t_entry_ms: np.ndarray, t_mae: np.ndarray, *, n_boot: int = C.N_BOOT, seed: int = C.SEED,
            mean_block: int = C.SH_BLOCK, draws: bool = False) -> dict:
    s, a = np.asarray(shadow, float), np.asarray(coded, float)
    wk = np.asarray(t_entry_ms, np.int64) // C.WEEK
    _, inv = np.unique(wk, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
    rng = np.random.default_rng(seed)

    def stat(Tx, ii):
        es, ea = np.abs(s[ii] - Tx).mean(), np.abs(a[ii] - Tx).mean()
        return es, ea, abs(C.PRIOR_CAP - Tx)

    allw = np.arange(len(s))
    es, ea, e4 = stat(T, allw)
    d1, d2 = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        Tb = float(np.quantile(t_mae[np.concatenate([groups[k] for k in pick])], 0.9))
        x, y, z = stat(Tb, stationary_idx(len(s), mean_block, rng))
        d1[b], d2[b] = x - y, x - z
    out = {"T": T, "weeks": int(len(s)), "err_shadow": float(es), "err_coded": float(ea), "err_pinned4": float(e4), "d1": float(es - ea), "d2": float(es - e4),
           "d1_q05": float(np.quantile(d1, 0.05)), "d1_q95": float(np.quantile(d1, 0.95)), "d2_q05": float(np.quantile(d2, 0.05)), "d2_q95": float(np.quantile(d2, 0.95)),
           "n_boot": n_boot, "seed": seed, "p_d1": float((1 + (d1 >= 0).sum()) / (n_boot + 1)), "p_d2": float((1 + (d2 >= 0).sum()) / (n_boot + 1))}
    out["pass"] = bool(out["d1_q95"] < 0 and out["d2_q95"] < 0)
    out["contra"] = bool(out["d2_q05"] > 0)
    if draws:
        out["_d1"], out["_d2"] = d1, d2
    return out


def pooled(cells: dict, keys) -> dict:
    """Equal-weight pool of the segments' d1 / d2: point = mean of the points; bootstrap = mean of the segments' draws with the
    same draw index (segments resampled independently; positive cross-segment dependence would widen it, disclosed)."""
    D1 = np.mean([cells[k]["_d1"] for k in keys], axis=0)
    D2 = np.mean([cells[k]["_d2"] for k in keys], axis=0)
    out = {"keys": list(keys), "D1": float(np.mean([cells[k]["d1"] for k in keys])), "D2": float(np.mean([cells[k]["d2"] for k in keys])),
           "D1_q05": float(np.quantile(D1, 0.05)), "D1_q95": float(np.quantile(D1, 0.95)), "D2_q05": float(np.quantile(D2, 0.05)), "D2_q95": float(np.quantile(D2, 0.95)),
           "p_D1": float((1 + (D1 >= 0).sum()) / (len(D1) + 1)), "p_D2": float((1 + (D2 >= 0).sum()) / (len(D2) + 1))}
    out["pass"] = bool(out["D1_q95"] < 0 and out["D2_q95"] < 0)
    out["contra"] = bool(out["D2_q05"] > 0)
    return out


def contest_segments(cells: dict, pool_is: dict, pool_ho: dict) -> dict:
    """Premise amendment (D-CAPTRUE-P: the ideation's every-segment rule has power about 0). IS: supports iff the equal-weight pool
    of bn:E1, bn:E2, bn:E3 and byL:IS passes (q95 of D1 and D2 < 0) and no IS segment contradicts; contradicts iff the pool
    contradicts (q05 of D2 > 0) or some IS segment does (q05 of d2 > 0). HO (pool of bn:HO and byL:HO): supports iff IS supports
    and the HO pool passes; contradicts iff the HO pool contradicts."""
    if pool_is["contra"] or any(cells[k]["contra"] for k in C.SH_IS):
        is_v = "contradicts"
    elif pool_is["pass"]:
        is_v = "supports"
    else:
        is_v = "inconclusive"
    if pool_ho["contra"]:
        ho_v = "contradicts"
    elif is_v == "supports" and pool_ho["pass"]:
        ho_v = "supports"
    else:
        ho_v = "inconclusive"
    return {"llm_in_sample": is_v, "clean_holdout": ho_v}
