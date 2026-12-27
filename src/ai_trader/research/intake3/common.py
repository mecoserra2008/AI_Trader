"""INTAKE3 shared constants and statistics (block INTAKE3, registered 6e3ae84). Pure functions except path constants."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake3"
TICKS = ROOT / "data" / "research" / "deribit_ticks"
KL = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
CUT = date(2026, 7, 1)
CUT_TS = datetime(2026, 7, 1, tzinfo=UTC)
FLOW0 = date(2024, 11, 21)          # first tick file
SAMPLE0 = date(2025, 1, 1)          # GEX / NBP sample start (41 days of flow accumulation first)
COVER0 = date(2024, 11, 28)         # COVERED: instruments first printed on / after this day
H_MS, DAY_MS = 3_600_000, 86_400_000
TAKER_RT = 2 * (5.5 + 2.0) / 1e4    # 15 bp
MAKER_RT = 2 * (2.0 + 1.3) / 1e4    # 6.6 bp (information only)
SEED = 20261227
N_PRIOR = 1497                      # INTAKE2 N (counts INTAKE1 and the prior trend / breakout trials)
COINS = ("BTC", "ETH")
PERP = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "/deribit_ticks" in s or "/opx/raw" in s:
        raise PermissionError(f"refusing to write {p}")
    return p


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return guard(OUT / name)


def ms_of(d: date, h: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000) + h * H_MS


def seg_of(d) -> str:
    d = d.date() if hasattr(d, "date") and not isinstance(d, date) else d
    return "IS" if d < CUT else "HO"


# ====================================================================== Black-Scholes greeks (no rates)
def bs_gamma(S, K, sig, tau):
    S, K, sig, tau = (np.asarray(a, float) for a in (S, K, sig, tau))
    with np.errstate(divide="ignore", invalid="ignore"):
        st = sig * np.sqrt(tau)
        d1 = (np.log(S / K) + 0.5 * st * st) / st
        g = norm.pdf(d1) / (S * st)
    return np.where((st > 0) & np.isfinite(g), g, 0.0)


def bs_vega(S, K, sig, tau):
    """dPrice / dsigma (sigma in decimals), price in units of the underlying currency (USD)."""
    S, K, sig, tau = (np.asarray(a, float) for a in (S, K, sig, tau))
    with np.errstate(divide="ignore", invalid="ignore"):
        st = sig * np.sqrt(tau)
        d1 = (np.log(S / K) + 0.5 * st * st) / st
        v = S * norm.pdf(d1) * np.sqrt(tau)
    return np.where((st > 0) & np.isfinite(v), v, 0.0)


# ====================================================================== statistics
def nw_var_mean(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v / n)


def nw_mean(x, lag: int = 5) -> dict:
    """Mean, NW t and one-sided p (mean > 0) / (mean < 0)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or x.std() == 0:
        return {"n": int(n), "mean": float(x.mean()) if n else float("nan"), "t": float("nan"), "p_pos": float("nan"), "p_neg": float("nan")}
    t = x.mean() / math.sqrt(max(nw_var_mean(x, lag), 1e-300))
    return {"n": int(n), "mean": float(x.mean()), "t": float(t), "p_pos": float(1 - norm.cdf(t)), "p_neg": float(norm.cdf(t))}


def ols_hac(y: np.ndarray, X: np.ndarray, groups: np.ndarray | None = None, lag: int = 5) -> dict:
    """OLS with Newey-West (groups None, rows in time order) or Driscoll-Kraay SEs (groups = time id per row: the
    cross-sectional sums of the scores per time id, then Bartlett over time ids in sorted order)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    sc = X * u[:, None]
    if groups is not None:
        g = np.asarray(groups)[ok]
        ug, inv = np.unique(g, return_inverse=True)
        S = np.zeros((len(ug), k))
        np.add.at(S, inv, sc)
    else:
        S = sc
    T = S.shape[0]
    V = S.T @ S
    for L in range(1, min(lag, T - 1) + 1):
        w = 1 - L / (lag + 1)
        G = S[L:].T @ S[:-L]
        V += w * (G + G.T)
    cov = XtX_inv @ V @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    r2 = 1 - (u @ u) / max(((y - y.mean()) @ (y - y.mean())), 1e-300)
    return {"b": b, "se": se, "t": b / np.where(se > 0, se, np.nan), "n": int(n), "T": int(T), "r2": float(r2)}


def verdict(est: float, p_right: float, p_wrong: float, alpha: float = 0.05) -> str:
    if not np.isfinite(est) or not np.isfinite(p_right):
        return "inconclusive"
    if p_right < alpha:
        return "supports"
    if p_wrong < alpha:
        return "contradicts"
    return "inconclusive"


def p_one(t: float, sign: int) -> tuple[float, float]:
    """(p in the registered direction, p in the opposite direction) from a t statistic; sign = +1 or -1."""
    if not np.isfinite(t):
        return float("nan"), float("nan")
    z = sign * t
    return float(1 - norm.cdf(z)), float(norm.cdf(z))


def bh(pvals: dict[str, float], q: float = 0.10) -> dict[str, dict]:
    items = [(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    m = len(items)
    srt = sorted(items, key=lambda kv: kv[1])
    adj, run = {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = srt[i]
        run = min(run, p * m / (i + 1))
        adj[k] = run
    return {k: {"p": v, "q_bh": adj.get(k, float("nan")), "reject": bool(adj.get(k, 1.0) <= q)} for k, v in pvals.items()}


def trailing_quantile_regime(x: np.ndarray, win: int = 90, min_n: int = 60) -> np.ndarray:
    """+1 if x[i] > the 2/3 quantile of x[i-win .. i-1] (finite, >= min_n), -1 if below the 1/3 quantile, 0 otherwise; NaN
    where undefined. Past values only."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        past = x[max(0, i - win):i]
        past = past[np.isfinite(past)]
        if len(past) < min_n or not np.isfinite(x[i]):
            continue
        hi, lo = np.quantile(past, 2 / 3), np.quantile(past, 1 / 3)
        out[i] = 1.0 if x[i] > hi else (-1.0 if x[i] < lo else 0.0)
    return out
