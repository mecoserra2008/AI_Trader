"""REP-TAILX-TF's model: TAILX's pooled Student-t offset and NB2 BASE vs FULL count forecasts (tailx.model.fit_t / fit_nb /
nb_score, imported unchanged), walked forward with a refit at every weekly origin on the TradFi panel, and the part tests.

Walk: at origin t, the pooled t is fitted on the panel's z subsample with event_ts < t; p0 = P(|z| > 4) under it; every row
gets x = ln((O + 1) / (n_own p0 + 1)) and offset ln(n_tgt p0); training rows are origins t' with t' + 7 d <= t; an origin is
scored iff it has >= 30 training rows (TAILX's rule). d = logS(FULL) - logS(BASE) per symbol-origin.

Part test (registered): per part, mean d over the part's symbol-origins; (i) TAILX's DM on the origin means (Newey-West lag
NB_LAG, HLN, t(n - 1)); (ii) the symbol-clustered t of the row-level d (t(G - 1)); decisive p = the larger of the two
one-sided p (mean d > 0). Bootstrap companions: origin and symbol bootstraps (B 2,000) of the mean with centred p.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.tftrait import common as C


def walk(tab: pl.DataFrame, zev: np.ndarray, zz: np.ndarray, own: str = "O", tgt: str = "N", k: float = C.K, first: int | None = None,
         last: int | None = None) -> dict:
    """Walk-forward BASE vs FULL on a TradFi origin table (columns sym, t, n_own, n_tgt, <own>, <tgt>). Scores origins in
    [first, last] (default all). Returns per-row arrays (t, sym, d, mu_b, mu_f, y, x) for scored rows and per-refit info."""
    from ai_trader.research.tailx.model import fit_nb, fit_t, nb_score, p_exceed

    tab = tab.sort("t", "sym")
    t = tab["t"].to_numpy().astype(np.int64)
    sym = tab["sym"].to_numpy()
    O, n_own = tab[own].to_numpy().astype(float), tab["n_own"].to_numpy().astype(float)
    y, n_tgt = tab[tgt].to_numpy().astype(float), tab["n_tgt"].to_numpy().astype(float)
    first = int(t.min()) if first is None else first
    last = int(t.max()) if last is None else last
    out = {k_: [] for k_ in ("t", "sym", "d", "mu_b", "mu_f", "y", "x", "n_tgt")}
    refits = []
    for r0 in np.unique(t):
        if r0 < first or r0 > last:
            continue
        tr = t + C.TGT_D * C.DAY <= r0
        te = t == r0
        if tr.sum() < C.MIN_TRAIN:
            refits.append({"t": C.iso(r0), "n_train": int(tr.sum()), "n_test": int(te.sum()), "scored": False})
            continue
        zm = (zev < r0) & np.isfinite(zz)
        nu, s = fit_t(zz[zm])
        p0 = p_exceed(k, nu, s)
        x = np.log((O + 1.0) / (n_own * p0 + 1.0))
        off = np.log(n_tgt * p0)
        fb = fit_nb(y[tr], off[tr], None)
        ff = fit_nb(y[tr], off[tr], x[tr, None])
        lb, mb = nb_score(fb, y[te], off[te], None)
        lf, mf = nb_score(ff, y[te], off[te], x[te, None])
        for k_, v in (("t", t[te]), ("sym", sym[te]), ("d", lf - lb), ("mu_b", mb), ("mu_f", mf), ("y", y[te]), ("x", x[te]), ("n_tgt", n_tgt[te])):
            out[k_].append(v)
        refits.append({"t": C.iso(r0), "n_train": int(tr.sum()), "n_test": int(te.sum()), "scored": True, "nu": nu, "s": s, "p0": p0,
                       "n_z": int(zm.sum()), "base": fb, "full": ff})
    rows = {k_: (np.concatenate(v) if v else np.array([])) for k_, v in out.items()}
    return {"rows": rows, "refits": refits}


def origin_means(t: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pl.DataFrame({"t": t, "d": d}).group_by("t").agg(pl.col("d").mean()).sort("t")
    return df["t"].to_numpy(), df["d"].to_numpy()


def part_test(t: np.ndarray, sym: np.ndarray, d: np.ndarray, reps: int = C.N_BOOT, seed: int = C.SEED, lag: int = C.NB_LAG) -> dict:
    """The registered part test on mean d > 0 (see the module docstring); contra iff the one-sided 95 % upper bound with the
    larger SE is below 0."""
    t, sym, d = np.asarray(t, np.int64), np.asarray(sym), np.asarray(d, float)
    ok = np.isfinite(d)
    t, sym, d = t[ok], sym[ok], d[ok]
    n = len(d)
    if n < 5:
        return {"rows": n, "mean": None, "pass": False, "contra": False, "decisive_p": None}
    tt, dd = origin_means(t, d)
    dmr = C.dm(dd, lag)
    cl = C.cluster_t(d, sym)
    m = float(d.mean())
    ps = [p for p in (dmr.get("p_gt"), cl.get("p_gt")) if p is not None]
    dec = max(ps) if len(ps) == 2 else None
    # upper bounds: origin-mean DM (mean of origin means) and the cluster SE around the row mean
    ub_dm = (dmr["mean_d"] + stats.t.ppf(0.95, max(dmr["n"] - 1, 1)) * dmr["se"]) if dmr.get("se") else None
    ub_cl = (m + stats.t.ppf(0.95, max(cl["G"] - 1, 1)) * cl["se"]) if cl.get("se") else None
    rng = np.random.default_rng(seed)
    uo = np.unique(t)
    io = {v: np.where(t == v)[0] for v in uo}
    us = np.unique(sym)
    js = {v: np.where(sym == v)[0] for v in us}
    bo, bs = np.empty(reps), np.empty(reps)
    for b in range(reps):
        ko = rng.choice(uo, len(uo))
        bo[b] = float(np.mean([dd[np.searchsorted(tt, v)] for v in ko]))
        ks = rng.choice(us, len(us))
        idx = np.concatenate([js[v] for v in ks])
        bs[b] = float(d[idx].mean())
    mo = float(dd.mean())
    p_bo = float((1 + np.sum(bo - mo >= mo)) / (1 + reps))
    p_bs = float((1 + np.sum(bs - m >= m)) / (1 + reps))
    ubs = [u for u in (ub_dm, ub_cl) if u is not None]
    return {"rows": n, "origins": int(len(uo)), "symbols": int(len(us)), "mean": m, "mean_of_origin_means": mo, "dm": dmr, "cluster": cl,
            "p_dm": dmr.get("p_gt"), "p_cluster": cl.get("p_gt"), "decisive_p": dec, "ub95_dm": ub_dm, "ub95_cluster": ub_cl,
            "p_boot_origin": p_bo, "p_boot_symbol": p_bs, "decisive_p_boot": max(p_bo, p_bs),
            "boot_origin_ci90": [float(np.percentile(bo, 5)), float(np.percentile(bo, 95))],
            "boot_symbol_ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "pass": bool(dec is not None and m > 0 and mo > 0 and dec < 0.05), "contra": bool(ubs and max(ubs) < 0)}


def describe(rows: dict, part_mask: np.ndarray) -> dict:
    y, mb, mf = rows["y"][part_mask], rows["mu_b"][part_mask], rows["mu_f"][part_mask]
    return {"obs": float(y.sum()), "exp_base": float(mb.sum()), "exp_full": float(mf.sum()), "rows": int(part_mask.sum())}


def quintile_ratio(rows: dict, part_mask: np.ndarray) -> dict | None:
    """Cost break-even read: observed target rate of the top FULL-forecast quintile vs the part's pooled observed rate."""
    if part_mask.sum() < 25:
        return None
    rate_f = rows["mu_f"][part_mask] / rows["n_tgt"][part_mask]
    y, n = rows["y"][part_mask], rows["n_tgt"][part_mask]
    q = np.quantile(rate_f, 0.8)
    top = rate_f >= q
    pooled = y.sum() / n.sum()
    return {"top_quintile_rate": float(y[top].sum() / n[top].sum()), "pooled_rate": float(pooled),
            "ratio": float(y[top].sum() / n[top].sum() / pooled) if pooled > 0 else None, "top_rows": int(top.sum())}


def joint_power(mean_eff: float, sd_origin: float, n_origins: int, alpha: float = 0.05) -> float:
    """Power of a one-sided t test on n origin means with sd sd_origin at a true mean mean_eff (normal approximation)."""
    if n_origins < 3 or not sd_origin or sd_origin <= 0:
        return float("nan")
    se = sd_origin / math.sqrt(n_origins)
    crit = stats.t.ppf(1 - alpha, n_origins - 1)
    return float(stats.norm.sf(crit - mean_eff / se))
