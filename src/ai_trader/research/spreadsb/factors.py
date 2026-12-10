"""SPREADSB factors: a fixed panel of liquid log returns, lagged rolling PCA (point in time), Bai-Ng IC_p2, VIF filter.

Registered in research/hypotheses.yaml (SPREADSB header, `factors`):
  panel   BTC, ETH, gold, Nasdaq-100 proxy, USD, long Treasuries, oil. 5m: Bybit BTCUSDT ETHUSDT XAUUSDT QQQUSDT TLTUSDT CLUSDT
          (no USD perp: USD absent at 5m); h1 / daily: yfinance BTC-USD ETH-USD GC=F QQQ TLT CL=F EURUSD=X (USD = -EURUSD).
  PCA     on returns standardised within a rolling window W (5m 30 days, h1 500 bars, daily 250 bars); refit on the first bar
          of each calendar month from bars <= refit - 1; a series enters a refit only with >= 90 % finite bars in the window;
          raw score at bar t = loadings(last refit <= t) . standardised returns(t)  (data <= t), and the REGRESSOR for bar t is
          the raw score of bar t - 1 (`lagged`), so the regression at t only sees data <= t - 1. Components are matched to the
          previous refit (permutation maximising |cos| over common series) and sign-flipped to a positive cosine.
  k       Bai-Ng (2002) IC_p2 on the training rows' standardised panel, k in 0..3.
  VIF     on the training rows of the full design; factors with VIF > 5 are dropped one at a time (largest first); the ECM
          core columns are never dropped.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.research.spreads2 import core as C

PANEL_5M = ("BTCUSDT", "ETHUSDT", "XAUUSDT", "QQQUSDT", "TLTUSDT", "CLUSDT")
PANEL_YF = ("BTC-USD", "ETH-USD", "GC=F", "QQQ", "TLT", "CL=F", "EURUSD=X")
WINDOW = {"5m": 30 * 288, "h1": 500, "d": 250}
KMAX = 3
MIN_COV = 0.9
VIF_MAX = 5.0
YDIR = C.ROOT / "data" / "research" / "spreads3" / "raw" / "yahoo"
SBRAW = C.ROOT / "data" / "research" / "spreadsb" / "raw"


# ------------------------------------------------------------------------------------------------------------ panel
def _bybit_close(sym: str) -> pd.Series:
    return C.klines(sym).close


def returns_panel(idx: pd.DatetimeIndex, freq: str) -> tuple[np.ndarray, list[str]]:
    """(n, m) log returns of the fixed panel on the strategy's bar grid; NaN before a series exists."""
    cols, names = [], []
    if freq == "5m":
        for s in PANEL_5M:
            c = _bybit_close(s)
            first = c.index.min()
            x = c.reindex(idx).ffill()
            r = np.array(np.log(x).diff().to_numpy(float), copy=True)
            r[np.asarray(idx <= first)] = np.nan
            cols.append(r)
            names.append(s)
    else:
        for tk in PANEL_YF:
            if freq == "h1":
                d = pd.read_parquet(SBRAW / f"yf1h_{tk.replace('=', '_')}.parquet").set_index("ts").close.sort_index()
                d = d[~d.index.duplicated()]
                # the yfinance 1h stamp is the bar OPEN; the close is known one hour later
                d.index = d.index + pd.Timedelta(hours=1)
            else:
                f = pd.read_parquet(YDIR / f"{tk.replace('=', '_')}_1d.parquet")
                d = f.drop_duplicates("date").set_index("date").close.sort_index()
                d.index = pd.DatetimeIndex(d.index)
                if tk in ("BTC-USD", "ETH-USD"):
                    # the crypto daily close of date d prints at d+1 00:00 UTC, after the strategy's d 21:00 UTC bar:
                    # make it known one day later (no look-ahead in the forecast's first step)
                    d.index = d.index + pd.Timedelta(days=1)
                if idx.tz is not None and d.index.tz is None:
                    d.index = d.index.tz_localize(idx.tz)
            ix = idx if (idx.tz is None) == (d.index.tz is None) else idx.tz_localize(None)
            x = d.reindex(d.index.union(ix)).ffill().reindex(ix)
            r = np.log(x.to_numpy(float))
            r = np.r_[np.nan, np.diff(r)]
            if tk == "EURUSD=X":
                r = -r  # USD
            cols.append(r)
            names.append("USD" if tk == "EURUSD=X" else tk)
    return np.column_stack(cols), names


# ------------------------------------------------------------------------------------------------------------ PCA
def _std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0)
    sd[~(sd > 0)] = 1.0
    return mu, sd


def pca_fit(X: np.ndarray, kmax: int = KMAX) -> tuple[np.ndarray, np.ndarray]:
    """Loadings (kmax, m) and eigenvalue shares of the correlation matrix of X (rows with NaN set to 0 after standardising)."""
    mu, sd = _std(X)
    Z = np.nan_to_num((X - mu) / sd)
    S = Z.T @ Z / max(len(Z) - 1, 1)
    w, V = np.linalg.eigh(S)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    k = min(kmax, V.shape[1])
    return V[:, :k].T, w[:k] / max(w.sum(), 1e-12)


def align(L: np.ndarray, names: list[str], Lp: np.ndarray | None, names_p: list[str] | None) -> np.ndarray:
    """Order / sign of the rows of L matched to the previous loadings Lp on the common series."""
    if Lp is None or not len(Lp):
        # first refit: sign so that the largest |loading| is positive
        s = np.sign(L[np.arange(len(L)), np.argmax(np.abs(L), 1)])
        return L * np.where(s == 0, 1, s)[:, None]
    common = [n for n in names if n in names_p]
    if not common:
        return L
    a = L[:, [names.index(n) for n in common]]
    b = Lp[:, [names_p.index(n) for n in common]]
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    cos = (a / np.where(na > 0, na, 1)) @ (b / np.where(nb > 0, nb, 1)).T  # (k_new, k_prev)
    k = len(L)
    kp = len(Lp)
    best, bp = -1.0, None
    for perm in itertools.permutations(range(k)):
        sc = sum(abs(cos[perm[j], j]) for j in range(min(k, kp)))
        if sc > best:
            best, bp = sc, perm
    out = L[list(bp)].copy()
    for j in range(min(k, kp)):
        if cos[bp[j], j] < 0:
            out[j] = -out[j]
    return out


@dataclass
class Rolling:
    raw: np.ndarray  # (n, KMAX) raw scores at t (data <= t)
    lagged: np.ndarray  # (n, KMAX) regressor for bar t = raw score of t - 1
    refits: list  # (bar index, series used, explained shares)


def refit_bars(idx: pd.DatetimeIndex, W: int) -> list[int]:
    m = pd.Series(np.arange(len(idx)), index=idx)
    per = idx.tz_localize(None).to_period("M") if idx.tz is not None else idx.to_period("M")
    firsts = m.groupby(per).first().to_numpy()
    return [int(b) for b in firsts if b >= W // 3]


def rolling_pca(R: np.ndarray, idx: pd.DatetimeIndex, names: list[str], W: int, kmax: int = KMAX,
                min_cov: float = MIN_COV) -> Rolling:
    n, m = R.shape
    raw = np.full((n, kmax), np.nan)
    refits = []
    bars = refit_bars(idx, W)
    Lp, np_ = None, None
    for j, b in enumerate(bars):
        lo = max(0, b - W)
        Xw = R[lo:b]  # bars <= b - 1
        cov = np.isfinite(Xw).mean(0)
        use = [i for i in range(m) if cov[i] >= min_cov and np.nanstd(Xw[:, i]) > 0]
        if len(use) < 2:
            continue
        nm = [names[i] for i in use]
        L, share = pca_fit(Xw[:, use], kmax)
        L = align(L, nm, Lp, np_)
        mu, sd = _std(Xw[:, use])
        end = bars[j + 1] if j + 1 < len(bars) else n
        Z = np.nan_to_num((R[b:end][:, use] - mu) / sd)
        sc = Z @ L.T
        raw[b:end, : sc.shape[1]] = sc
        refits.append({"bar": int(b), "ts": str(idx[b]), "series": nm, "share": share.tolist(), "loadings": L.tolist()})
        Lp, np_ = L, nm
    lagged = np.vstack([np.full((1, kmax), np.nan), raw[:-1]])
    return Rolling(raw, lagged, refits)


def bai_ng_k(X: np.ndarray, kmax: int = KMAX) -> tuple[int, list[float]]:
    """Bai-Ng IC_p2 over k = 0..kmax on a standardised (T, N) panel (columns with < 90 % coverage dropped)."""
    cov = np.isfinite(X).mean(0)
    X = X[:, cov >= MIN_COV]
    T, N = X.shape
    if N < 2 or T < 50:
        return 0, []
    mu, sd = _std(X)
    Z = np.nan_to_num((X - mu) / sd)
    U_, s, Vt = np.linalg.svd(Z, full_matrices=False)
    tot = (Z ** 2).sum()
    ics = []
    for k in range(0, min(kmax, N) + 1):
        V = (tot - (s[:k] ** 2).sum()) / (N * T)
        ics.append(math.log(max(V, 1e-300)) + k * (N + T) / (N * T) * math.log(min(N, T)))
    return int(np.argmin(ics)), ics


# ------------------------------------------------------------------------------------------------------------ VIF
def vif(X: np.ndarray) -> np.ndarray:
    """VIF of every column of X (no constant column in X; each auxiliary regression has one)."""
    X = np.asarray(X, float)
    n, k = X.shape
    out = np.full(k, np.nan)
    for j in range(k):
        y = X[:, j]
        O = np.column_stack([np.ones(n), np.delete(X, j, 1)])
        b, *_ = np.linalg.lstsq(O, y, rcond=None)
        r = y - O @ b
        tss = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (r @ r) / tss if tss > 0 else 0.0
        out[j] = 1.0 / max(1 - r2, 1e-12)
    return out


def vif_filter(X: np.ndarray, droppable: list[int], vmax: float = VIF_MAX) -> tuple[list[int], dict]:
    """Drop droppable columns with VIF > vmax one at a time (largest first). Returns the kept column indices and a log."""
    keep = list(range(X.shape[1]))
    log = {"dropped": [], "vif_before": None, "vif_after": None}
    v = vif(X[:, keep])
    log["vif_before"] = v.tolist()
    while True:
        cand = [(v[i], c) for i, c in enumerate(keep) if c in droppable and v[i] > vmax]
        if not cand:
            break
        _, c = max(cand)
        keep.remove(c)
        log["dropped"].append(int(c))
        v = vif(X[:, keep])
    log["vif_after"] = v.tolist()
    log["max_vif_core"] = float(max([v[i] for i, c in enumerate(keep) if c not in droppable], default=float("nan")))
    return keep, log
