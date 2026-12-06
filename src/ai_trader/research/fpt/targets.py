"""FPT targets from the hourly-tier label paths, and the row design shared with the NNX panel.

Family A (vol-scaled barriers), for k in K, side in {up, dn}, h in {1, 4, 24} h:
    T(k, side, h) = 1[U_h >= k sig_h]  (up)   /   1[D_h <= -k sig_h]  (down)
Family A2 (symmetric pairs +-k sig_h within h): outcome 0 = neither, 1 = up first, 2 = down first, 3 = ambiguous (both first
    reached in the same hour bar; resolved only on the fine tier or by the OHLC convention, see `ohlc_order`).
Survival view: first-passage hour e = min{j : U_j >= d} (1..24, 25 = not within 24 h) for any distance d; the hazard head
    and GLM-H read (d, e) on the grid GRID_H. Distances are in units of the desk's 1-hour sigma sig_1 so one scale serves
    every interval: barrier k sig_h is at d = k sqrt(h exp(lf_h) / exp(lf_1)).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.fpt import common as C

NJ = 24


def sig_cols(df: pl.DataFrame) -> dict[float, np.ndarray]:
    s = df["s"].to_numpy().astype(np.float64)
    lf = np.stack([df["lf1"].to_numpy(), df["lf4"].to_numpy(), df["lf24"].to_numpy()], -1).astype(np.float64)
    return {h: C.sig_h(s, lf, h) for h in (1, 4, 24)}


def paths(df: pl.DataFrame, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    U = df.select([f"U{i}" for i in range(1, NJ + 1)]).to_numpy().astype(dtype)
    D = df.select([f"D{i}" for i in range(1, NJ + 1)]).to_numpy().astype(dtype)
    return U, D


def target_names() -> list[str]:
    return [f"{k:g}_{s}_{h}" for h in C.H_HOURS for k in C.K for s in C.SIDES]


def touch_matrix(df: pl.DataFrame, U=None, D=None, sig=None) -> np.ndarray:
    """(n, 30) touch indicators in target_names() order; NaN where the window's path is unknown."""
    if U is None:
        U, D = paths(df)
    sig = sig or sig_cols(df)
    cols = []
    for h in C.H_HOURS:
        u, d = U[:, h - 1], D[:, h - 1]
        ok = np.isfinite(u) & np.isfinite(d) & np.isfinite(sig[h])
        for k in C.K:
            for side in C.SIDES:
                y = (u >= k * sig[h]) if side == "up" else (d <= -k * sig[h])
                cols.append(np.where(ok, y, np.nan).astype(np.float32))
    return np.stack(cols, 1)


def first_hour(P: np.ndarray, b: np.ndarray, up: bool) -> np.ndarray:
    """First j (1..n) with U_j >= b (up) or D_j <= -b (down), n = P.shape[1]; n + 1 if none; -1 if the path is unknown
    at or before the first touch (or anywhere, when there is no touch)."""
    n = P.shape[1]
    m = (P >= b[:, None]) if up else (P <= -b[:, None])
    nan = ~np.isfinite(P)
    f = np.where(m.any(1), m.argmax(1) + 1, n + 1)
    first_nan = np.where(nan.any(1), nan.argmax(1) + 1, n + 1)
    return np.where(first_nan <= np.minimum(f, n), -1, f)


def pair_outcome(U, D, sig_h: np.ndarray, k: float, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outcome codes (0 neither, 1 up first, 2 down first, 3 same-bar ambiguous, -1 unknown) + first hours (up, down)."""
    b = k * sig_h
    fu = first_hour(U[:, :h], b, True)
    fd = first_hour(D[:, :h], b, False)
    fu = np.where(fu > h, h + 1, fu)
    fd = np.where(fd > h, h + 1, fd)
    out = np.full(len(b), -1, dtype=np.int8)
    known = (fu >= 0) & (fd >= 0) & np.isfinite(b)
    neither = known & (fu > h) & (fd > h)
    up = known & (fu < fd)
    dn = known & (fd < fu)
    amb = known & (fu == fd) & (fu <= h)
    out[neither], out[up], out[dn], out[amb] = 0, 1, 2, 3
    return out, fu, fd


def ohlc_order(upbars: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """OHLC convention for a bar in which both sides are first reached: close >= open -> O-L-H-C (down first, code 2),
    else O-H-L-C (up first, code 1). hour is 1-based."""
    bit = (upbars.astype(np.int64) >> np.maximum(hour - 1, 0)) & 1
    return np.where(bit == 1, 2, 1).astype(np.int8)


def baseline_var_profile(df: pl.DataFrame, grid=C.GRID_H) -> np.ndarray:
    """Cumulative desk variance to each grid end, in sig_1^2 units: V(1) = 1, V(4) = 4 e^{lf4-lf1}, V(24) = 24 e^{lf24-lf1};
    linear in t between the known points (2 h between 1 and 4; 8 and 12 h between 4 and 24). Shape (n, len(grid))."""
    l1, l4, l24 = (df[c].to_numpy().astype(np.float64) for c in ("lf1", "lf4", "lf24"))
    v1 = np.ones_like(l1)
    v4 = np.maximum(4 * np.exp(l4 - l1), v1 * 1.01)
    v24 = np.maximum(24 * np.exp(l24 - l1), v4 * 1.01)
    out = []
    for t in grid:
        if t <= 1:
            out.append(v1 * t)
        elif t <= 4:
            out.append(v1 + (v4 - v1) * (t - 1) / 3)
        else:
            out.append(v4 + (v24 - v4) * (t - 4) / 20)
    return np.stack(out, 1)


# ------------------------------------------------------------------ row design (NNX inputs)


def design(df: pl.DataFrame, P: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """The 60 NNX row inputs for each label row: per-token X (43), market block M (8), sector one-hot (9); raw values
    (standardise inside each fold). P = NNE in-sample panel arrays incl. X, M, sector."""
    P = P or C.load_panel_is(("ts", "symbols", "X", "M", "sector", "features"))
    ts = P["ts"]
    ti = np.searchsorted(ts, df["ts"].to_numpy())
    if not np.array_equal(ts[ti], df["ts"].to_numpy()):
        raise ValueError("label rows not on the panel grid")
    j = df["sym"].to_numpy().astype(np.int64)
    X = P["X"][ti, j, :].astype(np.float32)
    M = P["M"][ti, :].astype(np.float32)
    secs = sorted(set(P["sector"].tolist()))
    S = np.zeros((len(df), len(secs)), dtype=np.float32)
    S[np.arange(len(df)), np.searchsorted(secs, P["sector"][j])] = 1.0
    names = [*map(str, P["features"]), *[f"m{i}" for i in range(M.shape[1])], *[f"sec_{s}" for s in secs]]
    return np.concatenate([X, M, S], 1), names


def standardise(X: np.ndarray, fit: np.ndarray, clip: float = 6.0) -> np.ndarray:
    mu = np.nanmean(X[fit], 0)
    sd = np.nanstd(X[fit], 0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (X - mu) / sd
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(Z, -clip, clip).astype(np.float32)
