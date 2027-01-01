"""MEC-FUTCLUS-BTC: where CME BTC sits among OSA-FUTCLUS-CAP's yearly futures clusters.

Panel: OSA-FUTCLUS-CAP's frozen z panel (clustr.fut.load_z: the 25 cotx/raw futures, roll-cleaned log returns over COTX's
EWMA sigma known at the previous close) plus BTC=F's z on the same calendar (cotx_data.clean_returns('BTC=F'), reindexed to
the panel's dates so the 25 series and their rows are unchanged). Origin Y (Jan 1): the 252 calendar rows before Y (pairwise
complete, >= 150 rows, NaN -> rho 0), average linkage on 1 - rho, cut by clustr.common.cut_matched at the classes' within-
pair count (46; BTC=F is its own class 'crypto', so the count is unchanged). Origins 2019 .. 2026 = trailing windows covering
calendar 2018 .. 2025 (the ideation's 'yearly 2018-2025'; an origin at 2018-01-01 would have 10 BTC rows < 150).
joined(Y) = BTC=F in the cluster that holds ES=F or NQ=F. X = sum of joined over the 8 origins.
Chance: BTC=F's 252-row window of a different origin Y' (a derangement of the 8 origins, row-aligned) placed into Y's window;
the chance rate p0 = mean joined over all (Y, Y' != Y), and the exact-by-simulation distribution of X* over N_PERM random
derangements; p = P(X* >= X).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.clusx import common as C


def load_z26() -> tuple[pd.DataFrame, list[str]]:
    from ai_trader.research import cotx_data as D
    from ai_trader.research.clustr import fut as F

    Z = F.load_z()
    d = D.clean_returns(C.BTCF)
    zb = (d["r"] / d["sigma"].shift(1)).replace([np.inf, -np.inf], np.nan)
    Z = Z.copy()
    Z[C.BTCF] = zb.reindex(Z.index)
    return Z, list(F.TICKERS) + [C.BTCF]


def window(Z: pd.DataFrame, year: int) -> tuple[np.ndarray, int]:
    i = int(Z.index.searchsorted(pd.Timestamp(year, 1, 1)))
    from ai_trader.research.clustr import common as CC

    return Z.to_numpy()[max(i - CC.W_FUT, 0):i], i


def classes(tk: list[str]) -> np.ndarray:
    from ai_trader.research.clustr import common as CC

    return np.array([CC.FUT_CLASS.get(t, "crypto") for t in tk])


def part(X: np.ndarray, tk: list[str], method: str = "average") -> tuple[np.ndarray, int]:
    from ai_trader.research.clustr import common as CC
    from ai_trader.research.clustr import fut as F

    rho = F.corr(X, CC.MIN_FUT_TRAIL)
    return CC.cut_matched(rho, CC.within_pairs(classes(tk)), method)


def joined(lab: np.ndarray, tk: list[str]) -> bool:
    b = lab[tk.index(C.BTCF)]
    return bool(any(lab[tk.index(e)] == b for e in C.EQ_TICKERS))


def year_row(Z: pd.DataFrame, tk: list[str], year: int, method: str = "average") -> dict:
    X, i = window(Z, year)
    lab, k = part(X, tk, method)
    b = lab[tk.index(C.BTCF)]
    mem = [tk[j] for j in np.flatnonzero(lab == b) if tk[j] != C.BTCF]
    eq = sorted({int(lab[tk.index(e)]) for e in C.EQ_TICKERS})
    return {"year": year, "k": int(k), "joined": joined(lab, tk), "btc_rows": int(np.isfinite(X[:, tk.index(C.BTCF)]).sum()),
            "btc_cluster": mem, "btc_singleton": len(mem) == 0, "eq_clusters": [[tk[j] for j in np.flatnonzero(lab == g)] for g in eq],
            "sizes": sorted([int(x) for x in np.bincount(lab)[1:] if x > 0], reverse=True)}


def donor_matrix(Z: pd.DataFrame, tk: list[str], years=C.FUT_ORIGINS, method: str = "average") -> np.ndarray:
    """J[a, b] = joined at origin years[a] with BTC=F's window taken from origin years[b] (row-aligned; b != a only; the
    diagonal, the observed statistic, is left NaN here)."""
    jb = tk.index(C.BTCF)
    wins = {y: window(Z, y)[0] for y in years}
    J = np.full((len(years), len(years)), np.nan)
    for a, ya in enumerate(years):
        for b, yb in enumerate(years):
            if a == b:
                continue
            X = wins[ya].copy()
            d = wins[yb][:, jb]
            n = min(len(X), len(d))
            X[:, jb] = np.nan
            X[-n:, jb] = d[-n:]
            lab, _ = part(X, tk, method)
            J[a, b] = float(joined(lab, tk))
    return J


def derangement_dist(J: np.ndarray, n: int = C.N_PERM, seed: int = C.SEED) -> np.ndarray:
    """X* over n uniformly drawn derangements (rejection sampling) of the origins."""
    rng = np.random.default_rng(seed)
    m = J.shape[0]
    out = np.empty(n)
    c = 0
    while c < n:
        p = rng.permutation(m)
        if np.any(p == np.arange(m)):
            continue
        out[c] = J[np.arange(m), p].sum()
        c += 1
    return out


def next_year_corr(Z: pd.DataFrame, tk: list[str], year: int, lab: np.ndarray) -> dict:
    """Arm: BTC=F's mean Pearson (pairwise complete, >= 40 rows per quarter) with the members of the ES / NQ cluster(s) vs the
    other futures, over the quarters of the origin year (the year the clusters are used)."""
    from ai_trader.research.clustr import common as CC
    from ai_trader.research.clustr import fut as F

    jb = tk.index(C.BTCF)
    eqg = {lab[tk.index(e)] for e in C.EQ_TICKERS}
    memb = np.array([lab[j] in eqg and j != jb for j in range(len(tk))])
    rest = np.array([(lab[j] not in eqg) and j != jb for j in range(len(tk))])
    out = []
    for q0, q1, _ in F.quarters(year):
        m = (Z.index >= q0) & (Z.index < q1)
        if m.sum() < CC.MIN_FUT_Q:
            continue
        r = F.corr(Z.to_numpy()[m], CC.MIN_FUT_Q)[jb]
        out.append({"q": str(q0.date()), "eq": float(np.nanmean(r[memb])) if memb.any() else None, "rest": float(np.nanmean(r[rest])) if rest.any() else None})
    return {"quarters": out}


# ============================================================================ PREMISE AMENDMENT (D-CLUSX-P): the size-based chance
def size_chance(lab: np.ndarray, tk: list[str]) -> float:
    """Chance that a series with no special tie to equities lands in the ES / NQ cluster at this origin: the share of the
    non-equity, non-BTC futures (22 of the 25) that sit in the cluster(s) holding ES=F or NQ=F. (The ideation's donor-year
    permutation is degenerate: a time-misaligned BTC series has near-zero correlation with everything and never joins any
    cluster, so its chance rate is 0 and X* = 0 always; premise step f.)"""
    from ai_trader.research.clustr import common as CC

    eqg = {lab[tk.index(e)] for e in C.EQ_TICKERS}
    others = [j for j, t in enumerate(tk) if CC.FUT_CLASS.get(t) not in ("equity", None)]
    return float(np.mean([lab[j] in eqg for j in others]))


def pb_tail(q, x: int) -> float:
    """P(X* >= x) for X* = a sum of independent Bernoulli(q_y) (Poisson-binomial, exact by convolution)."""
    d = np.array([1.0])
    for p in q:
        d = np.convolve(d, [1 - p, p])
    return float(d[x:].sum()) if x < len(d) else 0.0
