"""RELX-R2b inference engine on symbol x day cross-product matrices (written by relx_r2b_data pass).

Every regression of the 1m-resolution tests is a pooled OLS on a column subset of Z = [X, Y]; with the per (symbol, day)
cross-products C_sd = Z_sd' Z_sd this gives exactly: the pooled coefficients, CGM two-way (symbol, day) clustered covariance
(per-cluster scores s = C[x, y] - C[x, x] b), day-bootstrap replications (resampled daily totals), Rademacher multiplier
bootstraps of null scores (Hansen threshold tests) and out-of-sample squared-error sums per day for any fixed b
(SSE = C[y, y] - 2 b'C[x, y] + b'C[x, x] b).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_data as B

DAY = B.DAY
CUT_DAY = (B.CUT - B.G0) // DAY                   # first HO global day index
FIT_END_DAY = (1751328000000 - B.G0) // DAY       # 2025-07-01: IS fit / IS evaluation split (R2a 2-fold scheme)


class CPSet:
    """All symbols' cross-products of one group ('b' Binance targets, 'y' Bybit targets, '1' BTC / ETH Bybit 1m)."""

    def __init__(self, group: str, syms: list[str] | None = None) -> None:
        cps, days, tiers, sid, names = [], [], [], [], []
        for f in sorted((B.OUT / "cp").glob("*.npz")):
            s = f.stem
            if syms is not None and s not in syms:
                continue
            z = np.load(f)
            if f"cp_{group}" not in z.files or len(z[f"days_{group}"]) == 0:
                continue
            names.append(s)
            cps.append(z[f"cp_{group}"])
            days.append(z[f"days_{group}"])
            tiers.append(z[f"tier_{group}"] if f"tier_{group}" in z.files else np.zeros(len(z[f"days_{group}"]), np.int8))
            sid.append(np.full(len(z[f"days_{group}"]), len(names) - 1, np.int32))
        self.names = names
        self.cp = np.concatenate(cps)                  # float32 (N, k, k)
        self.day = np.concatenate(days).astype(np.int64)
        self.tier = np.concatenate(tiers)
        self.sid = np.concatenate(sid)
        self.seg = (self.day >= CUT_DAY).astype(np.int8)
        self.k = self.cp.shape[1]
        self.nday = int(self.day.max()) + 1

    def mask(self, seg: int | None = None, syms: list[str] | None = None, excl: list[str] | None = None,
             day_lo: int | None = None, day_hi: int | None = None) -> np.ndarray:
        m = np.ones(len(self.day), bool)
        if seg is not None:
            m &= self.seg == seg
        if syms is not None:
            m &= np.isin(self.sid, [self.names.index(s) for s in syms if s in self.names])
        if excl is not None:
            m &= ~np.isin(self.sid, [self.names.index(s) for s in excl if s in self.names])
        if day_lo is not None:
            m &= self.day >= day_lo
        if day_hi is not None:
            m &= self.day < day_hi
        return m

    def sub(self, m: np.ndarray, cols: list[int]) -> np.ndarray:
        idx = np.asarray(cols)
        return self.cp[m][:, idx][:, :, idx].astype(np.float64)


def solve(C: np.ndarray, nx: int) -> np.ndarray:
    """C: summed cross-product of [x (nx), y] -> OLS b."""
    return np.linalg.solve(C[:nx, :nx], C[:nx, nx])


def fit2w(cps: CPSet, m: np.ndarray, xcols: list[int], ycol: int, Csub: np.ndarray | None = None) -> dict:
    """Pooled OLS + CGM two-way (symbol, day) clustered covariance. Csub = cps.sub(m, xcols + [ycol]) if precomputed."""
    C = cps.sub(m, xcols + [ycol]) if Csub is None else Csub
    nx = len(xcols)
    T = C.sum(0)
    b = solve(T, nx)
    s = C[:, :nx, nx] - np.einsum("rkl,l->rk", C[:, :nx, :nx], b)
    sid, day = cps.sid[m], cps.day[m]

    def meat(g):
        _, inv = np.unique(g, return_inverse=True)
        G = np.zeros((inv.max() + 1, nx))
        np.add.at(G, inv, s)
        return G.T @ G

    Ms, Md, Mc = meat(sid), meat(day), s.T @ s
    A = np.linalg.inv(T[:nx, :nx])
    V = A @ (Ms + Md - Mc) @ A
    if (np.diag(V) <= 0).any():
        V1, V2 = A @ Ms @ A, A @ Md @ A
        V = np.where(np.diag(V1)[:, None] >= np.diag(V2)[:, None], V1, V2)
    Vd = A @ Md @ A
    se = np.sqrt(np.maximum(np.diag(V), 1e-300))
    n = float(T[0, 0]) if xcols[0] == 0 else float("nan")
    return {"b": b, "se": se, "V": V, "Vday": Vd, "n": n, "nsym": len(np.unique(sid)), "ndays": len(np.unique(day)),
            "T": T, "s": s}


def daily_totals(cps: CPSet, m: np.ndarray, cols: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(unique days, per-day summed cross-products of the column subset)."""
    C = cps.sub(m, cols)
    ud, inv = np.unique(cps.day[m], return_inverse=True)
    D = np.zeros((len(ud), len(cols), len(cols)))
    np.add.at(D, inv, C)
    return ud, D


def day_boot_weights(nd: int, B_: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(B_)]).astype(float)


def sse_daily(D: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-day (SSE, n) of y on x with fixed b; D = per-day cross-products of [c, x.., y] (c = constant first)."""
    nx = len(b)
    sse = D[:, nx, nx] - 2 * D[:, :nx, nx] @ b + np.einsum("dk,k->d", D[:, :nx, :nx] @ b, b)
    return sse, D[:, 0, 0]


def two_fold_masks(cps: CPSet, base: np.ndarray, horizon_days: int = 1) -> dict:
    """R2a 2-fold scheme: IS fit < 2025-07-01 - embargo, IS eval [2025-07-01, cutoff); HO fit = all IS - embargo, HO eval."""
    d = cps.day
    return {"IS": (base & (d < FIT_END_DAY - horizon_days), base & (d >= FIT_END_DAY) & (d < CUT_DAY)),
            "HO": (base & (d < CUT_DAY - horizon_days), base & (d >= CUT_DAY))}


def dm_daily(loss_a: np.ndarray, loss_b: np.ndarray) -> dict:
    """DM (HLN, NW lag 5) on daily loss differentials a - b (> 0: model b better)."""
    return S.dm_hln(loss_a - loss_b, 6)


def cell(est: float, se: float, sign: int, n=None, extra: dict | None = None) -> dict:
    z = est / se if se and np.isfinite(se) and se > 0 else np.nan
    d = {"est": float(est), "se": float(se), "lo": float(est - 1.96 * se), "hi": float(est + 1.96 * se), "z": float(z),
         "n": None if n is None else float(n)}
    if sign == 0:
        d.update({"p": S.p_two(z), "p_pos": S.p_one(z, 1), "p_neg": S.p_one(z, -1)})
    else:
        d.update({"p": S.p_one(z, sign), "p_opp": S.p_one(z, -sign)})
    if extra:
        d.update(extra)
    return d


def hansen_sup_wald(D: np.ndarray, base: list[int], extra: list[int], y: int, B_: int, rng: np.random.Generator) -> dict:
    """Sup over candidate thresholds k of the day-clustered Wald for the extra column(s) extra[k] added to the base model,
    with the Rademacher multiplier bootstrap of the null (base-model) day scores. D: per-day cross-products of all columns
    (indices refer to D). extra: list of column-index lists (one list per threshold)."""
    nb = len(base)
    T = D.sum(0)
    b0 = np.linalg.solve(T[np.ix_(base, base)], T[base, y])
    allc = sorted(set(base) | {c for e in extra for c in e})
    g = D[:, allc, y] - D[:, allc][:, :, base] @ b0                  # null day scores (nd, len(allc))
    pos = {c: i for i, c in enumerate(allc)}
    obs, Vs, Ainv, idx = [], [], [], []
    for e in extra:
        cols = base + e
        A = np.linalg.inv(T[np.ix_(cols, cols)])
        b = A @ T[cols, y]
        s = D[:, cols, y] - D[:, cols][:, :, cols] @ b
        V = A @ (s.T @ s) @ A
        sel = list(range(nb, len(cols)))
        Vee = V[np.ix_(sel, sel)]
        w = float(b[sel] @ np.linalg.solve(Vee, b[sel]))
        obs.append(w)
        Vs.append(np.linalg.inv(Vee))
        Ainv.append(A[sel])
        idx.append([pos[c] for c in cols])
    sup_obs = max(obs)
    eta = rng.choice([-1.0, 1.0], size=(B_, D.shape[0]))
    sc = eta @ g                                                      # (B, len(allc))
    sup_b = np.full(B_, -np.inf)
    for k in range(len(extra)):
        d = sc[:, idx[k]] @ Ainv[k].T                                 # (B, n_extra)
        w = np.einsum("bi,ij,bj->b", d, Vs[k], d)
        sup_b = np.maximum(sup_b, w)
    p = (1 + np.sum(sup_b >= sup_obs)) / (B_ + 1)
    return {"sup_wald": float(sup_obs), "wald_by_threshold": [float(x) for x in obs], "p": float(p), "B": B_}


def holm_cells(ps: list[float], m: int) -> list[float]:
    return [float(x) for x in S.holm_m(np.nan_to_num(np.asarray(ps, float), nan=1.0), m)]


def fmt(x, d=4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{d}f}" if abs(x) >= 10 ** -d else f"{x:.2e}"
