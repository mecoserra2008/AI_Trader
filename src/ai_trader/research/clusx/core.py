"""MEC-CLUS-UNMAP core: the by1h panel, the per-origin cluster block against budget-matched random pairs, and the PS-1(d)
simulator.

Panel (load_by): data/research/casclong/by1h through stresscorr.data.build_panel('by', ..) (one parquet at a time onto an
hourly grid; stresscorr.data.valid_bars removes filler runs >= 3 h and non-positive closes), bars opening in [2024-12-01,
2026-12-29); r_h = ln(c_h / c_{h-1}); BTCUSDT (Bybit by1h) is the factor. Universe: sighar.data.by_new_coins()'s crypto by1h
universe (by1h minus TradFi minus SPYUSDT, minus pegged tokens); 'bybit_only' = no casclong/bn1h file; 'unlabelled' = no
entry in the live effective sector map (config/sectors.yaml, overrides > sectors; read only) or the entry 'other'.

Origin o (the 1st, 00:00 UTC; i = the bar opening at o; CLUSTR / deskaud2 conventions):
  trailing   the 719 returns of [o - 720 h, o); btc_corr and beta on them (corr > 0.7 or < 300 pairs = btc_beta, excluded);
  eligible   a coin of the arm's group with its first return at or before i - 720 (720 h of history) and non-btc_beta.
             Point in time: unlike CLUSTR, eligibility does not ask for outcome coverage; pairs with < 300 complete outcome
             hours are simply not scored (in every partition alike);
  clusters   average linkage on 1 - rho of the trailing residuals e = r - beta r_btc (pairwise complete, >= 300 h; NaN -> 0),
             cut by common.cut_budget at the k whose within-pair count is closest to BUDGET_PER_COIN x n (CLUSTR's E3 label
             budget per coin, amendment 1's budget matching);
  comparator N_RANDOM random permutations of the cluster labels (the same sizes: budget-matched random pairs); their (sum r, n)
             are averaged;
  outcome    Pearson of two residual series over [o, o + 720 h) (>= 300 complete hours).
D = Delta_clus - Delta_random over the segment's origins (pooled within-minus-cross means; clustr.common.diff_stat, NW lag 2).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.clusx import common as C


# ============================================================================ panel
def universe() -> tuple[list[str], dict[str, str], dict]:
    """(symbols, tag per symbol: 'unlab' | 'lab' for Bybit-only coins, 'bn' for coins with a bn1h file), info."""
    from ai_trader.research.deskaud2.common import effective_sectors
    from ai_trader.research.sighar.data import by_new_coins
    from ai_trader.research.stresscorr.data import bn_universe, by_universe

    new, _, info = by_new_coins()
    uni, _ = by_universe()
    bn = set(bn_universe())
    lab = effective_sectors()
    tags = {}
    for s in uni:
        if s in C.PEGGED or s == "BTCUSDT" or s.startswith("SPY"):
            continue
        if s in bn:
            tags[s] = "bn"
        else:
            v = lab.get(s)
            tags[s] = "unlab" if (v is None or v == "other") else "lab"
    assert set(new) == {s for s, t in tags.items() if t != "bn"}, "by_new_coins and the tag rule disagree"
    return sorted(tags), tags, info


def load_by(symbols: list[str] | None = None) -> dict:
    from ai_trader.research.deskaud2.common import effective_sectors
    from ai_trader.research.stresscorr.data import build_panel

    syms, tags, info = universe()
    if symbols is not None:
        syms = [s for s in syms if s in set(symbols)]
    P = build_panel("by", syms, C.BY_T0, C.BY_END)
    P.pop("QV", None)
    lab = effective_sectors()
    P["tags"] = np.array(["btc"] + [tags[s] for s in P["symbols"][1:]], dtype=object)
    P["sectors"] = np.array(["btc"] + [lab.get(s) or "none" for s in P["symbols"][1:]], dtype=object)
    P["info"] = info
    return P


def listing_days(P: dict) -> dict[str, int | None]:
    """Listing time per symbol (sighar.data.listing_ms, frozen: launch time or a first bar after the file start)."""
    from ai_trader.research.sighar.data import listing_ms

    first = {s: (int(P["ts"][P["first"][j]]) if P["first"][j] < len(P["ts"]) else None) for j, s in enumerate(P["symbols"])}
    lm = listing_ms(P["symbols"][1:], first, C.BY_T0)
    return {s: v[0] for s, v in lm.items()}


# ============================================================================ origin block
def trailing(P: dict, i: int, cols: np.ndarray):
    """btc corr / beta on the 719 trailing returns and the trailing residual correlation of cols (deskaud2 helpers)."""
    from ai_trader.research.deskaud2 import sect as DS

    Wm = P["R"][i - C.W + 1:i]
    r, b, _, _ = DS._corr_beta(Wm[:, cols], Wm[:, 0], C.MIN_PAIR)
    return Wm, r, b


def eligible(P: dict, i: int, group_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns (>= 1) of the group with 720 h of history and non-btc_beta at origin index i, and their trailing betas."""
    cols = np.flatnonzero(group_mask & (P["first"] <= i - C.W))
    cols = cols[cols > 0]
    if len(cols) == 0:
        return cols, np.array([])
    _, r, b = trailing(P, i, cols)
    ok = np.isfinite(r) & (r <= C.CORR_THR)
    return cols[ok], b[ok]


def resid_corr(X: np.ndarray, xb: np.ndarray, beta: np.ndarray) -> np.ndarray:
    from ai_trader.research.deskaud2 import sect as DS

    E = X - beta[None, :] * xb[:, None]
    r, _ = DS.pair_corr(E, C.MIN_PAIR)
    return r


def block(P: dict, o: int, group_mask: np.ndarray, rng: np.random.Generator, variants=("sm",), young: np.ndarray | None = None,
          counts_only: bool = False, n_random: int = C.N_RANDOM) -> dict | None:
    """One origin of MEC-CLUS-UNMAP (and its arms): partitions from trailing data only, then (unless counts_only) the per-
    partition (sum r, n) of scored within / cross pairs, with 'rand' the mean over n_random permutations of 'sm'.
    variants: sm (average, budget), ward (Ward, budget), b15 (average, 1.5 x budget), share (average, BUDGET_SHARE x pairs), lab
    (the live labels);
    young (bool per panel column): adds 'sm_young' / 'rand_young' scored on pairs of two young coins only."""
    ts = P["ts"]
    i = int(np.searchsorted(ts, o))
    if i >= len(ts) or ts[i] != o or i - C.W < 0:
        return None
    cols, beta = eligible(P, i, group_mask)
    n = len(cols)
    if n < 6:
        return {"origin": int(o), "n": int(n)}
    Wm = P["R"][i - C.W + 1:i]
    rt = resid_corr(Wm[:, cols], Wm[:, 0], beta)
    tgt = C.BUDGET_PER_COIN * n
    parts, ks = {}, {}
    for v in variants:
        if v == "sm":
            parts[v], ks[v] = C.cut_budget(rt, tgt, "average")
        elif v == "ward":
            parts[v], ks[v] = C.cut_budget(rt, tgt, "ward")
        elif v == "b15":
            parts[v], ks[v] = C.cut_budget(rt, 1.5 * tgt, "average")
        elif v == "share":
            parts[v], ks[v] = C.cut_budget(rt, C.BUDGET_SHARE * n * (n - 1) / 2, "average")
        elif v == "lab":   # the live labels of the columns (the labelled control arm)
            parts[v] = np.asarray(P["sectors"][cols]).astype(str)
    iu, ju = np.triu_indices(n, 1)
    within = {k: (p[iu] == p[ju]) for k, p in parts.items()}
    sm = parts.get("sm")
    sizes = sorted([int(x) for x in np.bincount(sm)[1:] if x > 0], reverse=True) if sm is not None else []
    out = {"origin": int(o), "n": int(n), "cols": cols, "k": ks, "target": float(tgt), "pairs": int(len(iu)),
           "pairs_within": {k: int(w.sum()) for k, w in within.items()}, "sizes": sizes[:12], "singletons": int(sum(1 for x in sizes if x == 1)),
           "parts": parts}
    if counts_only:
        return out
    O = P["R"][i:min(i + C.W, len(ts))]
    rc = resid_corr(O[:, cols], O[:, 0], beta)
    rp = rc[iu, ju]
    ok = np.isfinite(rp)
    from ai_trader.research.clustr.common import sums

    S = {k: sums(rp[ok], w[ok]) for k, w in within.items()}
    masks = {"": ok}
    if young is not None:
        yc = young[cols]
        masks["_young"] = ok & yc[iu] & yc[ju]
        out["pairs_young"] = int(masks["_young"].sum())
        if "sm" in within:
            S["sm_young"] = sums(rp[masks["_young"]], within["sm"][masks["_young"]])
    if sm is not None:
        acc = {suf: np.zeros(4) for suf in masks}
        for _ in range(n_random):
            pr = rng.permutation(sm)
            w = pr[iu] == pr[ju]
            for suf, m in masks.items():
                acc[suf] += np.array(sums(rp[m], w[m]))
        for suf in masks:
            S["rand" + suf] = tuple(acc[suf] / n_random)
    out["sums"] = S
    out["pairs_scored"] = int(ok.sum())
    return out


def seg_blocks(P: dict, origins, group_mask, seed: int, **kw) -> list[dict]:
    out = []
    for o in origins:
        rng = np.random.default_rng(seed + int(o // C.H1))
        b = block(P, int(o), group_mask, rng, **kw)
        if b is not None and "parts" in b:
            out.append(b)
    return out


def seg_stat(bl: list[dict], a: str = "sm", b: str = "rand", lag: int = C.UNMAP_LAG, mult: float | None = None) -> dict:
    from ai_trader.research.clustr.common import diff_stat

    bl = [x for x in bl if "sums" in x and a in x["sums"] and b in x["sums"]]
    if len(bl) < 3:
        return {"verdict": "inconclusive", "origins": len(bl), "D": None, "p": 1.0}
    return diff_stat(np.array([x["sums"][a] for x in bl]), np.array([x["sums"][b] for x in bl]), lag, mult)


def strip(bl: list[dict]) -> list[dict]:
    return [{k: v for k, v in x.items() if k not in ("cols", "parts")} | {"origin": C.iso(x["origin"])} for x in bl]


# ============================================================================ PS-1(d) simulator
def _month_index(ts: np.ndarray) -> np.ndarray:
    m = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)
    return m - m.min()


def simulate(P: dict, betas: np.ndarray, sds: np.ndarray, rng: np.random.Generator, *, alt: float = 0.25, delta: float = 0.0,
             n_groups: int = 40, mode: str = "null", alt_load: np.ndarray | None = None, groups: np.ndarray | None = None) -> dict:
    """A panel with the real BTC returns and presence mask, coin returns = beta r_btc + s u (REDATA's simulator's form),
    u = sqrt(1 - a_j - rho_t) e + sqrt(a_j) F_alt + sqrt(rho_t) F_block, Student-t(4) unit-variance draws; rho_t = delta x
    a lognormal (sigma 1, mean 1) multiplier per 4-week block. mode 'null': no block factor (delta ignored); 'persistent':
    each coin in one of n_groups fixed random blocks; 'transient': a fresh random block assignment every calendar month (the
    trailing month's blocks say nothing about the next month's). alt_load (per column) replaces the common a_j = alt; groups
    (an integer code per column) replaces the random persistent blocks (e.g. the labels)."""
    R = P["R"]
    T, N = R.shape
    t4 = lambda shape: rng.standard_t(4, shape) / math.sqrt(2.0)   # noqa: E731
    F_alt = t4(T)
    if mode != "null" and delta > 0:
        nb = T // (28 * 24) + 1
        rho = np.minimum(delta * np.repeat(np.exp(rng.standard_normal(nb) - 0.5), 28 * 24)[:T], 0.5)
        F_blk = t4((T, n_groups))
        if mode == "persistent":
            g_static = rng.integers(0, n_groups, N) if groups is None else np.asarray(groups, int)
            F_blk = t4((T, max(n_groups, int(g_static.max()) + 1)))
        else:
            mi = _month_index(P["ts"])
            g_month = rng.integers(0, n_groups, (int(mi.max()) + 1, N))
    else:
        rho = np.zeros(T)
    S = np.full_like(R, np.nan)
    S[:, 0] = R[:, 0]
    rb = np.nan_to_num(R[:, 0])
    ar = np.arange(T)
    for j in range(1, N):
        if not np.isfinite(betas[j]):
            continue
        a = alt if alt_load is None else float(alt_load[j])
        a = min(a, 0.9 - float(rho.max()))
        u = np.sqrt(np.maximum(1 - a - rho, 0.01)) * t4(T) + math.sqrt(a) * F_alt
        if mode == "persistent" and delta > 0:
            u += np.sqrt(rho) * F_blk[:, g_static[j]]
        elif mode == "transient" and delta > 0:
            u += np.sqrt(rho) * F_blk[ar, g_month[mi, j]]
        S[:, j] = np.where(np.isfinite(R[:, j]), betas[j] * rb + sds[j] * u, np.nan)
    Q = {**P, "R": S}
    if mode == "persistent" and delta > 0:
        Q["truth"] = g_static
    return Q
