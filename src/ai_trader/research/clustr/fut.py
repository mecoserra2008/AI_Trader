"""OSA-FUTCLUS-CAP: yearly correlation clusters vs the fixed asset classes for the futures sleeve.

Panel: the 25 futures files in data/research/cotx/raw with data before 2005 (common.FUT_CLASS; classes rates 4, fx 6, metals
4, energy 2, equity index 3, ags 6), daily roll-cleaned log returns from cotx_data.clean_returns (frozen COTX code), vol-
standardised z_t = r_t / sigma_{t-1} (COTX's EWMA sigma, lambda 0.97, known at the previous close), on the union calendar of
their dates (a market without a row that day is missing; pairwise-complete statistics).

Yearly origin Y (Jan 1): clusters = average linkage on 1 - rho over the last 252 calendar rows before Y (pairwise complete,
>= 150 rows; NaN -> rho 0). PREMISE AMENDMENT (D-CLUS-P, before registration): the tree is cut at the k whose within-cluster
pair count is closest to the classes' 46 within pairs (budget-matched cut, common.cut_matched; ties -> the larger k), not at the
ideation's fixed k = 6: at k = 6 average linkage gives one cluster of 9-17 futures plus singletons (about 3x the classes'
within pairs), and the pooled within-minus-cross Delta is not comparable across blocking budgets. Outcome: for each quarter of year Y, Pearson of each pair over the quarter's rows
(>= 40 complete rows). Per quarter: (sum r, n) of within and cross pairs for the clusters and for the classes on the same
pairs; D = Delta_clus - Delta_class (pooled within-minus-cross means over the era's quarters), NW SE lag 4 quarters, one-sided
95 % Student-t bounds (T - 1 df). Rule per era: supports iff D > 0 and lb95 > 0; contradicts iff ub95 < 0. llm_in_sample:
supports iff F1 (2006-15, 40 quarters) and F2 (2016-26H1, 42) support; contradicts iff either contradicts. clean_holdout: HO
(2026Q3, 2026Q4 to 12-22; 2 quarters). Arms (no verdict weight): the ideation's fixed k = 6 (average); Ward budget-matched and Ward k = 6; k by the gap statistic (Tibshirani, column-permuted
references, B 20, k 2-12); PCA explained share of PC1-PC3 of the trailing correlation matrix (descriptive); random partitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.clustr import common as C

TICKERS = tuple(C.FUT_CLASS)


def load_z() -> pd.DataFrame:
    return load_z_until(C.FUT_END)


def load_z_until(end: str) -> pd.DataFrame:
    from ai_trader.research import cotx_data as D

    cols = {}
    for tk in TICKERS:
        d = D.clean_returns(tk)
        z = d["r"] / d["sigma"].shift(1)
        cols[tk] = z
    Z = pd.DataFrame(cols).sort_index()
    Z = Z[(Z.index <= pd.Timestamp(end))]
    return Z.replace([np.inf, -np.inf], np.nan)


def corr(X: np.ndarray, min_n: int) -> np.ndarray:
    from ai_trader.research.deskaud2 import sect as DS

    r, _ = DS.pair_corr(X, min_n)
    return r


def quarters(year: int) -> list[tuple[pd.Timestamp, pd.Timestamp, float]]:
    return [(pd.Timestamp(year, m, 1), pd.Timestamp(year + (m == 10), (m + 3 - 1) % 12 + 1, 1), year + (m - 1) / 12) for m in (1, 4, 7, 10)]


def era_of(qpos: float) -> str | None:
    for e, (lo, hi) in C.FUT_ERAS.items():
        if lo <= qpos < hi:
            return e
    return None


def gap_k(X: np.ndarray, rng, B: int = 20, kmax: int = 12) -> int:
    """Tibshirani gap statistic for average-linkage clusters on 1 - rho; references permute each column independently."""
    def logW(Y):
        rho = corr(Y, C.MIN_FUT_TRAIL)
        d = 1 - np.where(np.isfinite(rho), rho, 0.0)
        np.fill_diagonal(d, 0)
        out = []
        for k in range(1, kmax + 1):
            lab = np.ones(len(d), int) if k == 1 else C.cut_tree(rho, k, "average")
            w = 0.0
            for g in np.unique(lab):
                m = lab == g
                if m.sum() > 1:
                    w += d[np.ix_(m, m)].sum() / (2 * m.sum())
            out.append(np.log(max(w, 1e-12)))
        return np.array(out)

    lw = logW(X)
    ref = []
    for _ in range(B):
        Y = X.copy()
        for j in range(Y.shape[1]):
            Y[:, j] = rng.permutation(Y[:, j])
        ref.append(logW(Y))
    ref = np.array(ref)
    gap = ref.mean(0) - lw
    s = ref.std(0, ddof=1) * np.sqrt(1 + 1 / B)
    for k in range(1, kmax):
        if gap[k - 1] >= gap[k] - s[k]:
            return k
    return kmax


def year_parts(Zv: np.ndarray, dates: pd.DatetimeIndex, year: int, arms: bool, rng) -> dict | None:
    i = int(dates.searchsorted(pd.Timestamp(year, 1, 1)))
    if i < C.W_FUT:
        return None
    X = Zv[i - C.W_FUT:i]
    rho = corr(X, C.MIN_FUT_TRAIL)
    classes = np.array([C.FUT_CLASS[t] for t in TICKERS])
    sm, ksm = C.cut_matched(rho, C.within_pairs(classes), "average")
    parts = {"class": classes, "sm": sm, "avg6": C.cut_tree(rho, C.K_FUT, "average")}
    out = {"year": year, "parts": parts, "k_sm": ksm}
    if arms:
        parts["ward6"] = C.cut_tree(rho, C.K_FUT, "ward")
        parts["ward_sm"], out["k_ward_sm"] = C.cut_matched(rho, C.within_pairs(classes), "ward")
        kg = gap_k(np.nan_to_num(X), rng)
        out["k_gap"] = kg
        parts["avg_gap"] = C.cut_tree(rho, max(kg, 2), "average")
        parts["random"] = rng.permutation(parts["sm"])
        c = np.where(np.isfinite(rho), rho, 0.0)
        ev = np.sort(np.linalg.eigvalsh((c + c.T) / 2))[::-1]
        out["pca_share_pc1_3"] = [float(x) for x in (ev[:3] / ev.sum())]
    out["ari_class"] = C.ari(parts["sm"], classes)
    out["ari_class_avg6"] = C.ari(parts["avg6"], classes)
    out["within_pairs"] = {k: C.within_pairs(v) for k, v in parts.items()}
    out["sizes"] = sorted([int(x) for x in np.bincount(parts["sm"])[1:] if x > 0], reverse=True)
    out["sizes_avg6"] = sorted([int(x) for x in np.bincount(parts["avg6"])[1:] if x > 0], reverse=True)
    out["members"] = {str(g): [TICKERS[j] for j in np.flatnonzero(parts["sm"] == g)] for g in np.unique(parts["sm"])}
    return out


def run_blocks(Z: pd.DataFrame, counts_only: bool = False, arms: bool = True, seed: int = C.SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    Zv, dates = Z.to_numpy(), Z.index
    n = Zv.shape[1]
    iu, ju = np.triu_indices(n, 1)
    out = []
    for year in range(2006, 2027):
        yp = year_parts(Zv, dates, year, arms, rng)
        if yp is None:
            continue
        within = {k: (np.asarray(v)[iu] == np.asarray(v)[ju]) for k, v in yp["parts"].items()}
        for q0, q1, qpos in quarters(year):
            e = era_of(qpos)
            m = (dates >= q0) & (dates < q1)
            if e is None or m.sum() < 20:
                continue
            row = {"year": year, "q": str(q0.date()), "era": e, "rows": int(m.sum()),
                   "pairs_within": {k: int(w.sum()) for k, w in within.items()}}
            if not counts_only:
                rp = corr(Zv[m], C.MIN_FUT_Q)[iu, ju]
                ok = np.isfinite(rp)
                row["sums"] = {k: C.sums(rp[ok], w[ok]) for k, w in within.items()}
                row["pairs_scored"] = int(ok.sum())
            out.append(row)
        yp_out = {k: v for k, v in yp.items() if k != "parts"}
        out.append({"year_info": yp_out})
    return out


def era_stat(rows: list[dict], era: str, variant: str = "sm", mult: float | None = None) -> dict:
    q = [r for r in rows if r.get("era") == era and "sums" in r and variant in r["sums"]]
    if len(q) < 3:
        return {"verdict": "inconclusive", "origins": len(q), "D": None, "p": 1.0,
                **({"D_simple": float(np.mean([_d(r, variant) - _d(r, 'class') for r in q]))} if q else {})}
    SA = np.array([r["sums"][variant] for r in q])
    SB = np.array([r["sums"]["class"] for r in q])
    return C.diff_stat(SA, SB, C.FUT_LAG, mult)


def _d(r, k):
    aW, nW, aC, nC = r["sums"][k]
    return aW / nW - aC / nC if nW > 0 and nC > 0 else np.nan


# ============================================================================ PS-1(d) simulator
def simulate(Z: pd.DataFrame, rng, rho_cls: float, groups_by_year: dict | None = None, mkt: float = 0.05) -> pd.DataFrame:
    """Vol-standardised panel with the real presence mask: z = sqrt(mkt) M + sqrt(rho) F_group + sqrt(1 - mkt - rho) e,
    Student-t(4) unit-variance factors. groups_by_year[year] (one label per ticker) sets the planted blocks per calendar
    year (default = the classes every year); rho_cls = 0 is the no-group null."""
    dates = Z.index
    T, N = Z.shape
    t4 = lambda shape: rng.standard_t(4, shape) / np.sqrt(2.0)   # noqa: E731
    M = t4(T)
    names = sorted(set(C.FUT_CLASS.values()))
    F = t4((T, len(names)))
    code = {s: i for i, s in enumerate(names)}
    S = np.sqrt(1 - mkt - rho_cls) * t4((T, N)) + np.sqrt(mkt) * M[:, None]
    if rho_cls > 0:
        years = dates.year.to_numpy()
        for y in np.unique(years):
            g = groups_by_year.get(int(y)) if groups_by_year else None
            g = g if g is not None else [C.FUT_CLASS[t] for t in TICKERS]
            m = years == y
            idx = np.array([code[s] for s in g])
            S[m] += np.sqrt(rho_cls) * F[np.ix_(m, idx)]
    S[~np.isfinite(Z.to_numpy())] = np.nan
    return pd.DataFrame(S, index=dates, columns=Z.columns)


def drift_groups(rng, frac: float = 0.3, block: int = 2) -> dict:
    """Planted blocks that drift from the classes: per `block`-year regime, a share frac of the tickers loads on another
    class's factor (regime shifts such as gold with rates or energy with equities)."""
    names = sorted(set(C.FUT_CLASS.values()))
    out = {}
    for y0 in range(2004, 2028, block):
        g = []
        for t in TICKERS:
            c = C.FUT_CLASS[t]
            g.append(rng.choice([s for s in names if s != c]) if rng.random() < frac else c)
        for y in range(y0, y0 + block):
            out[y] = g
    return out
