"""V1CH common layer: paths, segments, the v1c-analog composer and vectorised statistics (registered 7653dfc, block V1CH).

The analog uses the frozen Book v1 construction (bookv1.spec.compose, imported, not copied): per-stream BOOKX vol scaling,
CRYPTO = sum over ACTIVE coin streams of (1/6) v_i, FUT = one stream, a zero CARRY cluster so K = 3 (e_k = M / 3 as v1c),
L_k, M and the 0.60 crypto cap.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "v1ch"
SEED = 20261227
REPS, BLOCK = 4000, 20.0
IS0, CUT, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-17")
OFF0 = pd.Timestamp("2021-01-01")                  # official v1c IS start (the 1.40)
N_SLOTS = 6
FUT = "TRENDSR|FUT|V11_trendonly"
CARRY0 = "CARRY0"                                  # zero carry stream (keeps K = 3)
FLOOR = 20e6
LB1 = 271                                          # daily warm-up bars (trendx.breadth.LB1 = trend_zoo.lookback_bars(1))
COINS6 = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
THR_C = 2.0 * 0.07583976814068627                  # frozen H-BOOKV1-Fc K2 / success DD threshold (2 x v1cP p95)
THR_B = 2.0 * 0.07508172679075231                  # frozen H-BOOKV1-Fb threshold (2 x v1bP p95)
T_BAR = 1.04
H_DAYS = 182


def vol_scale_daily(W: pd.DataFrame) -> pd.DataFrame:
    """BOOKX registered ex-ante scaling (daily kind) applied column-wise."""
    from ai_trader.research.bookx import book as B

    return B.vol_scale(W, pd.Series("daily", index=W.columns))


def compose_analog(Vc: pd.DataFrame, active: pd.DataFrame, v_fut: pd.Series) -> pd.Series:
    """v1c-analog daily book. Vc: vol-scaled coin streams (date x coin); active: date x coin booleans (the selection rule);
    v_fut: the vol-scaled FUT stream. Returns the book (v1c = v1b without carry; carry cluster identically 0)."""
    from ai_trader.research.bookv1 import spec as SP

    idx = Vc.index
    coins = list(Vc.columns)
    V = Vc.copy()
    V[FUT] = v_fut.reindex(idx)
    V[CARRY0] = 0.0
    act = active.reindex(index=idx, columns=coins).fillna(False).astype(bool)
    act[FUT] = True
    act[CARRY0] = True
    cl = {SP.CRYPTO: {c: 1.0 / N_SLOTS for c in coins}, "FUT": {FUT: 1.0}, "CARRY": {CARRY0: 1.0}}
    raw = pd.DataFrame(0.0, index=idx, columns=[CARRY0])
    bk = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP, active=act, notional=("CARRY",), raw=raw)
    return bk["book"] - bk["contrib_CARRY"]


def seg(x: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    return x.loc[lo:hi].fillna(0.0).to_numpy(float)


def sharpe(x: np.ndarray, ppy: float = 365.0) -> float:
    x = np.asarray(x, float)
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * math.sqrt(ppy)) if s > 0 else float("nan")


def sharpe_rows(X: np.ndarray, ppy: float = 365.0) -> np.ndarray:
    """Sharpe of every row of X (paths x days)."""
    m = X.mean(axis=1)
    s = X.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, m / s * math.sqrt(ppy), np.nan)


def nw_t_rows(X: np.ndarray, lag: int = 10) -> np.ndarray:
    """Newey-West (Bartlett, lag) t of the mean of every row; identical to bookx.book.nw_t per row."""
    n = X.shape[1]
    m = X.mean(axis=1, keepdims=True)
    E = X - m
    v = (E * E).sum(axis=1) / n
    for k in range(1, min(lag, n - 1) + 1):
        v = v + 2 * (1 - k / (lag + 1)) * (E[:, k:] * E[:, :-k]).sum(axis=1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, m[:, 0] / np.sqrt(v / n), np.nan)


def maxdd_rows(X: np.ndarray) -> np.ndarray:
    """Max drawdown MAGNITUDE (positive fraction) of compounded simple returns, per row; the bookv1.spec.max_dd convention
    (peaks from the first day's equity on), which the frozen H-BOOKV1-Fc read uses."""
    eq = np.cumprod(1.0 + X, axis=1)
    peak = np.maximum.accumulate(eq, axis=1)
    return np.maximum(0.0, -(eq / peak - 1.0).min(axis=1))


def summary(x: np.ndarray) -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as B

    x = np.asarray(x, float)
    return {"days": len(x), "sharpe": sharpe(x), "nw_t": B.nw_t(x), "ann_ret": float(x.mean() * 365), "vol": float(x.std(ddof=1) * math.sqrt(365)),
            "max_dd": SP.max_dd(x)}


def sb_idx(n: int, reps: int = REPS, block: float = BLOCK, seed: int = SEED) -> np.ndarray:
    from ai_trader.research.volmon import sizing as Z

    return Z.sb_indices(n, reps, block, seed)


def boot_sharpes(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return sharpe_rows(np.asarray(x, float)[idx])


def q(a: np.ndarray, ps=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{round(p * 100):02d}": float(np.quantile(a, p)) for p in ps} if len(a) else {}
