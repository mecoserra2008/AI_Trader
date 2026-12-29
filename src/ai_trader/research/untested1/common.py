"""UNTESTED-1 common: constants, guarded writes, HAC t with a fixed lag, OLS with HAC, Holm, Sidak, record helper.

Registered: research/hypotheses_pending/UNTESTED1.yaml (654c89f). Pure functions; no lake writes.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "untested1"
AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
CUT = datetime(2026, 7, 1, tzinfo=UTC)
SEED = 20261229
REG_COMMIT = "654c89f"
# flow_1m internal split
FLOW_START = datetime(2026, 11, 7, tzinfo=UTC)
PART_B = datetime(2026, 12, 3, tzinfo=UTC)
FLOW_END = datetime(2026, 12, 28, tzinfo=UTC)
FWD_FROM = datetime(2026, 11, 8, tzinfo=UTC)

LEDGER_FAMILY = {"flow": "FORECAST", "regime": "FORECAST", "volatility": "FORECAST", "panel": "XS", "ECMDTW": "RV",
                 "shock": "TREND", "microstructure": "GEOMETRY", "data_quality": "OTHER"}
META2_PRIOR = {"H-ED-4": 0.151, "H-ED-1": 0.100, "H-F4": 0.087, "H-AN1": 0.083, "H-ED-3": 0.067, "H-ED-2": 0.050,
               "H-S3": 0.049, "H-VC6": 0.049, "H-VC7": 0.049, "H-F1": 0.047, "H-F3": 0.047, "H-PAN6": 0.047, "H-AN2": 0.033}


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"UNTESTED-1 refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(name: str, obj: Any) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")
    return p


def load_json(name: str) -> Any:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, datetime):
        return o.isoformat()
    return str(o)


def nw_t(x, lag: int) -> dict:
    """Mean, Newey-West t (Bartlett, fixed lag), n, one-sided p (> 0 and < 0) from Student-t(n-1). iid t if n < 10."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"mean": float(x.mean()) if n else float("nan"), "t": float("nan"), "n": n, "p_gt": float("nan"), "p_lt": float("nan")}
    m = x.mean()
    e = x - m
    if n < 10:
        se = x.std(ddof=1) / np.sqrt(n)
    else:
        var = e @ e / n
        for k in range(1, min(lag, n - 1) + 1):
            var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
        se = np.sqrt(max(var, 1e-300) / n)
    t = float(m / se) if se > 0 else float("nan")
    return {"mean": float(m), "t": t, "n": n, "p_gt": float(stats.t.sf(t, n - 1)), "p_lt": float(stats.t.cdf(t, n - 1))}


def ols_hac(y, X, lag: int) -> dict:
    """OLS with an intercept column already in X; HAC (Bartlett) covariance; returns beta, cov, r2, n."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for j in range(1, lag + 1):
        G = u[j:].T @ u[:-j]
        S += (1 - j / (lag + 1)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (e @ e) / ss if ss > 0 else float("nan")
    return {"beta": b, "cov": cov, "r2": float(r2), "n": int(n)}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((k, v) for k, v in p.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sidak(p: float, n: int) -> float:
    if p is None or not np.isfinite(p) or n <= 0:
        return float("nan")
    return float(1 - (1 - p) ** n)


def segment_of(ts: datetime) -> str:
    return "llm_in_sample" if ts < CUT else "clean_holdout"
