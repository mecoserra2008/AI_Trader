"""OSA-CLUS-SECT: point-in-time hierarchical clusters vs the live sector labels on Binance bn1h residuals beyond btc_beta.

Panel: REDATA's REP-SECT-BN panel unchanged (redata.sect.load_panel: bn1h + refresh, REDATA's screen, live effective labels
from config/sectors.yaml without 'other' / 'gold' / 'btc', BTCUSDT the factor, pegged / gold symbols excluded).

At each month-start origin o (the 1st, 00:00 UTC; an origin belongs to an era iff o >= lo and o + 720 h <= hi), with i the
bar opening at o (deskaud2.sect.origin_block's conventions, unchanged):
  classification  live btc_corr on the 719 returns of [o - 720 h, o) (corr > 0.7 or < 300 pairs = btc_beta, fail closed);
  beta            OLS slope on BTC over the same returns;
  eligible        labelled, 720 h of history, non-btc_beta, >= 300 finite outcome returns (pairs the live rule does not
                  already cluster: btc_beta coins are excluded, a coin is never paired with itself);
  clusters        average linkage on 1 - rho of the trailing residuals e = r - beta r_btc over the same 719 returns
                  (pairwise complete, >= 300 hours; NaN -> rho 0). PREMISE AMENDMENT (D-CLUS-P, before registration):
                  the tree is cut at the k whose within-cluster pair count is closest to the labels' within-pair count
                  at that origin (budget-matched cut, common.cut_matched; ties -> the larger k), not at the ideation's
                  fixed k = 12: at k = 12 average linkage gives one giant cluster plus about ten singletons, so the
                  clusters would block 2-4.6x the label clause's pairs and the pooled within-minus-cross Delta is not
                  comparable across blocking budgets (at equal budget it ranks the blocked sets by their mean outcome
                  correlation). k = 12 is kept as an arm;
  outcome         Pearson of two residual series over [o, o + 720 h) (>= 300 complete hours), as deskaud2.
Per origin: (sum r, n) of within and cross pairs for the labels and for the clusters on the SAME pairs. D = Delta_clus -
Delta_lab (pooled within-minus-cross means over the era's origins); NW SE (lag 2 monthly origins) on the linearised per-origin
terms; one-sided 95 % Student-t bounds (T - 1 df). Rule per era: supports iff D > 0 and lb95 > 0; contradicts iff ub95 < 0.
llm_in_sample: supports iff E2 and E3 support; contradicts iff E2 or E3 contradicts (E1 2021-22 reported). clean_holdout: HO.
Arms (no verdict weight): the ideation's fixed k = 12 (average), Ward budget-matched and Ward k = 12, average k 8 / 16, a
2,160 h cluster window (budget-matched), the union rule (label or cluster), and a random partition with the budget-matched
clusters' sizes (a placebo: its Delta should be about 0).
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.clustr import common as C

VARIANTS = ("sm", "avg12", "ward_sm", "ward12", "avg8", "avg16", "w2160", "union", "random")


def month_origins(era: str) -> np.ndarray:
    lo, hi = C.CLUS_ERAS[era]
    from datetime import UTC, datetime

    d = datetime.fromtimestamp(lo / 1000, UTC)
    out = []
    y, m = d.year, d.month
    if d.day != 1 or d.hour != 0:
        m += 1
    while True:
        if m > 12:
            y, m = y + 1, 1
        o = C.ms(y, m, 1)
        if o >= hi:
            break
        if o + C.W_CLUS * C.H1 <= hi:
            out.append(o)
        m += 1
    return np.array(out, dtype=np.int64)


def _trail_corr(W: np.ndarray, js: np.ndarray, b: np.ndarray) -> np.ndarray:
    from ai_trader.research.deskaud2 import sect as DS

    E = W[:, js] - b[js - 1][None, :] * W[:, [0]]
    r, _ = DS.pair_corr(E, C.MIN_PAIR)
    return r


def origin_block(P: dict, o: int, counts_only: bool = False, variants=VARIANTS, rng: np.random.Generator | None = None) -> dict | None:
    """One origin: eligible coins, labels, clusters (trailing data only) and, unless counts_only, the per-partition sums of
    the outcome residual correlations."""
    from ai_trader.research.deskaud2 import common as DC
    from ai_trader.research.deskaud2 import sect as DS

    ts, R = P["ts"], P["R"]
    i = int(np.searchsorted(ts, o))
    if i >= len(ts) or ts[i] != o or i - DC.CORR_W < 0:
        return None
    W = R[i - DC.CORR_W + 1:i]
    O = R[i:min(i + DC.CORR_W, len(ts))]
    r, b, n, _ = DS._corr_beta(W[:, 1:], W[:, 0], DC.CORR_MIN_OBS)
    hist = P["first"][1:] <= i - DC.CORR_W
    known = np.isfinite(r)
    beta_cl = ~known | (r > DC.CORR_THR)
    nout = np.isfinite(O[:, 1:]).sum(0)
    elig = hist & ~beta_cl & (nout >= C.MIN_PAIR)
    js = np.flatnonzero(elig) + 1
    if len(js) < max(C.K_CLUS, 3):
        return {"origin": int(o), "n": int(len(js))}
    labs = P["sectors"][js].astype(str)
    rt = _trail_corr(W, js, b)
    parts = {"lab": labs}
    tgt = C.within_pairs(labs)
    ks = {}
    if "sm" in variants:
        parts["sm"], ks["sm"] = C.cut_matched(rt, tgt, "average")
    if "ward_sm" in variants:
        parts["ward_sm"], ks["ward_sm"] = C.cut_matched(rt, tgt, "ward")
    if "avg12" in variants:
        parts["avg12"] = C.cut_tree(rt, C.K_CLUS, "average")
    if "ward12" in variants:
        parts["ward12"] = C.cut_tree(rt, C.K_CLUS, "ward")
    if "avg8" in variants:
        parts["avg8"] = C.cut_tree(rt, 8, "average")
    if "avg16" in variants:
        parts["avg16"] = C.cut_tree(rt, 16, "average")
    if "w2160" in variants and i - C.W_ARM >= 0:
        W2 = R[i - C.W_ARM + 1:i]
        _, b2, _, _ = DS._corr_beta(W2[:, 1:], W2[:, 0], DC.CORR_MIN_OBS)
        parts["w2160"], ks["w2160"] = C.cut_matched(_trail_corr(W2, js, b2), tgt, "average")
    if "random" in variants and "sm" in parts:
        g = rng if rng is not None else np.random.default_rng(C.SEED + int(o // C.H1))
        parts["random"] = g.permutation(parts["sm"])
    iu, ju = np.triu_indices(len(js), 1)
    within = {k: (v[iu] == v[ju]) for k, v in parts.items()}
    if "union" in variants and "sm" in within:
        within["union"] = within["lab"] | within["sm"]
    sizes = np.bincount(parts["sm"])[1:] if "sm" in parts else np.array([])
    out = {"origin": int(o), "n": int(len(js)), "syms": [P["symbols"][j] for j in js],
           "sizes": sorted([int(s) for s in sizes if s > 0], reverse=True), "parts": {k: np.asarray(v).astype(str).tolist() for k, v in parts.items()},
           "pairs_within": {k: int(v.sum()) for k, v in within.items()}, "pairs": int(len(iu)),
           "overlap_lab_sm": int((within["lab"] & within["sm"]).sum()) if "sm" in within else None, "k": ks}
    if counts_only:
        return out
    E = O[:, js] - b[js - 1][None, :] * O[:, [0]]
    rc, _ = DS.pair_corr(E, C.MIN_PAIR)
    rp = rc[iu, ju]
    ok = np.isfinite(rp)
    out["sums"] = {k: C.sums(rp[ok], w[ok]) for k, w in within.items()}
    out["pairs_scored"] = int(ok.sum())
    return out


def era_blocks(P: dict, era: str, counts_only: bool = False, variants=VARIANTS, rng=None) -> list[dict]:
    out = []
    for o in month_origins(era):
        b = origin_block(P, int(o), counts_only, variants, rng)
        if b is not None and "parts" in b:
            out.append(b)
    return out


def era_stat(bl: list[dict], variant: str = "sm", mult: float | None = None) -> dict:
    bl = [b for b in bl if "sums" in b and variant in b["sums"]]
    if len(bl) < 3:
        return {"verdict": "inconclusive", "origins": len(bl), "D": None, "p": 1.0}
    SA = np.array([b["sums"][variant] for b in bl])
    SB = np.array([b["sums"]["lab"] for b in bl])
    return C.diff_stat(SA, SB, C.CLUS_LAG, mult)


def strip(bl: list[dict]) -> list[dict]:
    """Per-origin rows for the json outputs (no symbol / partition lists)."""
    return [{k: v for k, v in b.items() if k not in ("syms", "parts")} for b in bl]


# ============================================================================ PS-1(d) simulator
def simulate(P: dict, betas, sds, rng, delta: float, groups: np.ndarray | None = None, alt: float = 0.25) -> dict:
    """REDATA's simulator (redata.sect.simulate: the real BTC returns, presence mask, betas and residual sds; a common alt
    factor; a block factor with time-varying strength delta). groups (one per column, BTC first) sets the planted blocks;
    default = the labels. The returned panel carries the real labels."""
    from ai_trader.research.redata import sect as S

    Pg = P if groups is None else {**P, "sectors": groups}
    Q = S.simulate(Pg, betas, sds, rng, delta=delta, alt=alt)
    return {**Q, "sectors": P["sectors"]}


def drifted_groups(P: dict, rng, frac: float = 0.5) -> np.ndarray:
    """Planted blocks that differ from the labels: a share frac of the labelled coins is moved to a random other label."""
    secs = P["sectors"].copy()
    names = sorted(set(secs[1:]))
    for j in range(1, len(secs)):
        if rng.random() < frac:
            secs[j] = rng.choice([s for s in names if s != secs[j]])
    return secs
