"""XMACRO common: constants, paths, Garman-Klass, QLIKE, OLS with smearing, DM (HLN), Driscoll-Kraay slope, verdicts,
multiple testing and a streamed model confidence set.

Registered: research/hypotheses_pending/XMACRO.yaml (9727ced). Pure functions, no lake writes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xmacro"
REPORT_DIR = ROOT / "research" / "reports" / "xmacro_2026-12-29"
HOUR_MS = 3_600_000
CUT = pd.Timestamp("2026-07-01", tz="UTC")
CUT_DATE = pd.Timestamp("2026-07-01")
IS_LAST_DATE = pd.Timestamp("2026-06-30")
SEED = 20261229
ALPHA = 0.05
GK_FLOOR = 1e-8
COMPLETE = 0.92
GK_C = 2.0 * math.log(2.0) - 1.0

VERDICT_IDS = ("H-XMAC-1", "H-XMAC-1s", "H-XMAC-1r", "H-XMAC-1ES", "H-XMAC-1NQ", "H-XMAC-1YM", "H-XMAC-1RTY",
               "H-XMAC-2", "H-XMAC-3", "H-XMAC-3e", "H-XMAC-4", "H-XMAC-4d", "H-XMAC-6", "H-XMAC-7")


def to_ms(x) -> np.ndarray:
    """Epoch milliseconds of a datetime-like Series / Index / array, whatever its stored unit."""
    return pd.to_datetime(pd.Series(x), utc=True).dt.as_unit("ms").astype("int64").to_numpy()


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/xmacro or the report folder (never data/lake)."""
    p = Path(p).resolve()
    ok = OUT.resolve() in p.parents or REPORT_DIR.resolve() in p.parents
    if not ok:
        raise SystemExit(f"XMACRO refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ================================================================================= measures
def garman_klass(o, h, l, c) -> np.ndarray:
    o, h, l, c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
    gk = 0.5 * np.log(h / l) ** 2 - GK_C * np.log(c / o) ** 2
    return np.maximum(gk, GK_FLOOR)


def qlike(y, f) -> np.ndarray:
    r = np.asarray(y, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1.0


# ================================================================================= OLS
def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def fit_forecast(Xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray) -> tuple[float, np.ndarray, float]:
    """OLS on log variance; variance forecast exp(x'b) * mean(exp(e)) (Duan smearing). Returns (F, b, smear)."""
    b, e = ols(Xtr, ytr)
    smear = float(np.mean(np.exp(e)))
    return float(np.exp(xte @ b) * smear), b, smear


def expanding_forecasts(df: pd.DataFrame, models: dict[str, list[str]], y: str, avail: np.ndarray, min_rows: int,
                        window: int | None = None) -> pd.DataFrame:
    """For each row j: fit every model on rows i with avail[i] <= t_j (their target ended by origin j) and finite inputs;
    forecast row j. `avail` = the time each row's target ends; origins must be sorted by `t` (df['t'])."""
    t = df["t"].to_numpy()
    out = {m: np.full(len(df), np.nan) for m in models}
    Y = df[y].to_numpy(dtype=float)
    mats = {m: np.column_stack([np.ones(len(df))] + [df[c].to_numpy(dtype=float) for c in cols]) for m, cols in models.items()}
    for j in range(len(df)):
        tr = avail <= t[j]
        for m, X in mats.items():
            ok = tr & np.isfinite(Y) & np.isfinite(X).all(axis=1)
            idx = np.flatnonzero(ok)
            if window is not None:
                idx = idx[-window:]
            if len(idx) < min_rows or not np.isfinite(X[j]).all():
                continue
            out[m][j], _, _ = fit_forecast(X[idx], Y[idx], X[j])
    return pd.DataFrame(out, index=df.index)


# ================================================================================= inference
def nw_lrv(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    v = float(x @ x) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(x[k:] @ x[:-k]) / n
    return v


def dm_test(d: np.ndarray, lag: int) -> dict:
    """One-sided DM on the mean loss differential d (H1: mean d < 0). NW (Bartlett) variance; verdict p uses the HLN
    correction with h = lag + 1 and a t(n - 1) reference; the plain normal p is reported."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return {"n": n, "mean_d": float(d.mean()) if n else None, "t": None, "p_lt": None, "p_gt": None}
    m = float(d.mean())
    lrv = nw_lrv(d, lag)
    se = math.sqrt(max(lrv, 1e-300) / n)
    t = m / se
    h = lag + 1
    k = (n + 1 - 2 * h + h * (h - 1) / n) / n
    t_hln = t * math.sqrt(k) if k > 0 else t
    return {"n": n, "mean_d": m, "se": se, "t": t, "t_hln": t_hln,
            "p_lt": float(stats.t.cdf(t_hln, n - 1)), "p_gt": float(stats.t.sf(t_hln, n - 1)),
            "p_lt_normal": float(stats.norm.cdf(t)), "p_gt_normal": float(stats.norm.sf(t)), "lag": lag}


def dk_slope(df: pd.DataFrame, y: str, controls: list[str], x: str, unit: str, time: str, lag: int) -> dict:
    """Pooled OLS: unit-specific intercepts and unit-specific control slopes, one common slope on x. Driscoll-Kraay SE
    (Bartlett, lag) over `time`; p from t(T - 1). Returns the slope, SE, t, one-sided p's and partial r."""
    d = df[[y, x, unit, time] + controls].dropna()
    units = sorted(d[unit].unique())
    cols, names = [], []
    for u in units:
        m = (d[unit] == u).to_numpy(dtype=float)
        cols.append(m)
        names.append(f"c_{u}")
        for c in controls:
            cols.append(m * d[c].to_numpy(dtype=float))
            names.append(f"{c}_{u}")
    cols.append(d[x].to_numpy(dtype=float))
    names.append(x)
    X = np.column_stack(cols)
    Y = d[y].to_numpy(dtype=float)
    b, e = ols(X, Y)
    bread = np.linalg.pinv(X.T @ X)
    S = pd.DataFrame(X * e[:, None]).groupby(d[time].to_numpy()).sum().sort_index().to_numpy()
    T = S.shape[0]
    meat = S.T @ S
    for k in range(1, min(lag, T - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        G = S[k:].T @ S[:-k]
        meat += w * (G + G.T)
    V = bread @ meat @ bread
    se = float(math.sqrt(max(V[-1, -1], 1e-300)))
    t = float(b[-1] / se)
    df_ = T - 1
    return {"slope": float(b[-1]), "se": se, "t": t, "dates": int(T), "rows": int(len(d)), "df": df_,
            "p_gt": float(stats.t.sf(t, df_)), "p_lt": float(stats.t.cdf(t, df_)),
            "partial_r": float(t / math.sqrt(t * t + df_)), "lag": lag}


def seg_verdict(est: float | None, p_right: float | None, p_wrong: float | None, alpha: float = ALPHA) -> str:
    """std rule. est is signed so that the registered direction is est > 0 (pass -mean_d for DM claims)."""
    if est is None or p_right is None or not np.isfinite(est):
        return "inconclusive"
    if est > 0 and p_right < alpha:
        return "supports"
    if est < 0 and p_wrong < alpha:
        return "contradicts"
    return "inconclusive"


def combine(is_v: str, ho_v: str) -> str:
    if is_v == "supports" and ho_v == "supports":
        return "supports"
    if is_v == "contradicts" and ho_v == "contradicts":
        return "contradicts"
    return "inconclusive"


def holm(p: dict[str, float]) -> dict[str, float]:
    ks = sorted(p, key=lambda k: p[k])
    m, out, run = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def bh(p: dict[str, float]) -> dict[str, float]:
    ks = sorted(p, key=lambda k: p[k])
    m, out, run = len(ks), {}, 1.0
    for i in range(m - 1, -1, -1):
        k = ks[i]
        run = min(run, p[k] * m / (i + 1))
        out[k] = run
    return out


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - p) ** n)


# ================================================================================= MCS (streamed)
def sb_indices(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """One stationary-bootstrap index draw (Politis-Romano, mean block length `block`)."""
    p = 1.0 / block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if restart[i] else (idx[i - 1] + 1) % n
    return idx


def mcs(losses: pd.DataFrame, alpha: float = 0.10, block: float = 3.0, reps: int = 2000, seed: int = SEED) -> dict:
    """Hansen-Lunde-Nason MCS with the T_max statistic. Bootstrap means are streamed (reps x models), never a reps x n
    matrix. Returns the surviving set and the elimination order with MCS p-values."""
    L = losses.dropna()
    names = list(L.columns)
    X = L.to_numpy(dtype=float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, X.shape[1]))
    for r in range(reps):
        boot[r] = X[sb_indices(n, block, rng)].mean(axis=0)
    mu = X.mean(axis=0)
    alive = list(range(len(names)))
    order, pmax = [], 0.0
    while len(alive) > 1:
        a = np.array(alive)
        d = mu[a] - mu[a].mean()
        db = boot[:, a] - boot[:, a].mean(axis=1, keepdims=True)
        se = db.std(axis=0, ddof=1)
        t = d / np.maximum(se, 1e-300)
        tb = ((db - d) / np.maximum(se, 1e-300)).max(axis=1)
        p = float((tb >= t.max()).mean())
        pmax = max(pmax, p)
        if p >= alpha:
            break
        worst = int(a[int(np.argmax(t))])
        order.append({"model": names[worst], "p_mcs": pmax})
        alive.remove(worst)
    return {"n": int(n), "alpha": alpha, "set": [names[i] for i in alive], "eliminated": order,
            "mean_loss": {names[i]: float(mu[i]) for i in range(len(names))}, "p_final": pmax}


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.isoformat()
    return x
