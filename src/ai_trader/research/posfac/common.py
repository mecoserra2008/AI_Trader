"""POSFAC common layer (block POS, registered 3c35c03): paths, segments, Newey-West DM / Clark-West statistics, Holm / BH,
a Driscoll-Kraay OLS, trailing z-scores and the PCA factor. Pure numpy; unit-tested offline (tests/test_posfac.py).

Outputs go to scratchpad/posfac/out only (the guard refuses data/lake and the irreplaceable options / tick history).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "scratchpad" / "posfac" / "out"
H = 3_600_000
DAY = 86_400_000
SEED = 20261229
T_IS0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
T_OOS0 = int(datetime(2023, 1, 1, tzinfo=UTC).timestamp() * 1000)
T_CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
MAJORS = ("BTCUSDT", "ETHUSDT")
SECONDARIES = ("H-POS-1b", "H-POS-1P", "H-POS-1L", "H-POS-2", "H-POS-3", "H-POS-4", "H-POS-5")
Z_DAYS, Z_MIN_DAYS, Z_CLIP = 365, 90, 4.0


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "deribit_ticks" in s:
        raise PermissionError(f"refusing to write {p}")
    return Path(p)


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return guard(OUT / name)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def save(name: str, obj) -> None:
    out(name).write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")


def load(name: str):
    return json.loads(out(name).read_text(encoding="utf-8"))


# ====================================================================== inference
def nw_var(x: np.ndarray, lag: int) -> float:
    """Bartlett long-run variance of x (the FUNDR persist.nw_t convention)."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v)


def dm(d: np.ndarray, lag: int) -> dict:
    """One-sided DM on a per-origin loss-difference series d (positive = the challenger is better); normal reference."""
    from scipy.stats import norm

    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return {"n": int(len(d)), "mean": None, "t": None, "p_one": None, "p_neg": None}
    v = nw_var(d, lag)
    t = float(d.mean() / math.sqrt(v / len(d))) if v > 0 else float("nan")
    return {"n": int(len(d)), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "t": t, "p_one": float(1 - norm.cdf(t)), "p_neg": float(norm.cdf(t))}


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p values (monotone, capped at 1); None stays None."""
    items = sorted([(v, k) for k, v in p.items() if v is not None])
    m = len(items)
    out_, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out_[k] = run
    return {k: out_.get(k) for k in p}


def bh(p: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg q values."""
    items = sorted([(v, k) for k, v in p.items() if v is not None])
    m = len(items)
    q, run = {}, 1.0
    for i in range(m - 1, -1, -1):
        v, k = items[i]
        run = min(run, v * m / (i + 1))
        q[k] = run
    return {k: q.get(k) for k in p}


def seg_verdict(mean: float | None, p_one: float | None, p_neg: float | None, p_adj: float | None = None) -> str:
    """Block SEGMENT RULE: supports iff registered sign with (adjusted) one-sided p < 0.05; contradicts iff the opposite sign
    with raw one-sided p < 0.05."""
    if mean is None or p_one is None:
        return "inconclusive"
    pa = p_one if p_adj is None else p_adj
    if mean > 0 and pa < 0.05:
        return "supports"
    if mean < 0 and p_neg is not None and p_neg < 0.05:
        return "contradicts"
    return "inconclusive"


def overall(vi: str, vh: str) -> str:
    if vi == "supports" and vh == "supports":
        return "supports"
    if vi == "contradicts":
        return "contradicts"
    return "inconclusive"


def ols_dk(y: np.ndarray, X: np.ndarray, tid: np.ndarray, lag: int) -> dict:
    """OLS with Driscoll-Kraay covariance (scores summed per time id, Bartlett lag), no small-sample factor."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    s = X * u[:, None]
    ts, inv = np.unique(tid, return_inverse=True)
    S = np.zeros((len(ts), X.shape[1]))
    np.add.at(S, inv, s)
    Om = S.T @ S
    for k in range(1, lag + 1):
        G = S[k:].T @ S[:-k]
        Om += (1 - k / (lag + 1)) * (G + G.T)
    V = XtX_inv @ Om @ XtX_inv
    return {"b": b, "V": V, "u": u, "T": int(len(ts)), "n": int(len(y))}


# ====================================================================== features
def trailing_z(t: np.ndarray, x: np.ndarray, days: int = Z_DAYS, min_n: int = Z_MIN_DAYS * 3, clip: float = Z_CLIP) -> np.ndarray:
    """z_t = (x_t - mean) / sd over finite values at rows with time in [t - days, t) (the current row excluded); NaN until
    min_n finite values exist; clipped to +-clip. Rows must be sorted by t."""
    t = np.asarray(t, np.int64)
    x = np.asarray(x, float)
    n = len(t)
    ok = np.isfinite(x)
    xs = np.where(ok, x, 0.0)
    c1, c2, cn = np.r_[0.0, np.cumsum(xs)], np.r_[0.0, np.cumsum(xs * xs)], np.r_[0, np.cumsum(ok)]
    lo = np.searchsorted(t, t - days * DAY, side="left")
    hi = np.arange(n)
    m = cn[hi] - cn[lo]
    mu = (c1[hi] - c1[lo]) / np.maximum(m, 1)
    var = (c2[hi] - c2[lo]) / np.maximum(m, 1) - mu * mu
    sd = np.sqrt(np.maximum(var, 0))
    good = ok & (m >= min_n) & (sd > 0)
    z = np.full(n, np.nan)
    z[good] = (x[good] - mu[good]) / sd[good]
    return np.clip(z, -clip, clip)


def avg_factor(Z: np.ndarray, min_k: int = 3) -> np.ndarray:
    """Simple standardised average of the finite columns; NaN when fewer than min_k are finite."""
    Z = np.asarray(Z, float)
    k = np.isfinite(Z).sum(1)
    with np.errstate(invalid="ignore"):
        f = np.nanmean(np.where(np.isfinite(Z), Z, np.nan), axis=1)
    f[k < min_k] = np.nan
    return f


def pc1(Ztr: np.ndarray) -> np.ndarray:
    """First principal component loadings of Ztr (missing set to 0, columns centred), sign so the first loading is >= 0."""
    Z = np.nan_to_num(np.asarray(Ztr, float))
    Z = Z - Z.mean(0)
    C = Z.T @ Z / max(len(Z) - 1, 1)
    w, V = np.linalg.eigh(C)
    v = V[:, np.argmax(w)]
    return v if v[0] >= 0 else -v


def latest_known(kn: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the last row with known_ts <= t (rows sorted by event time), -1 if none."""
    km = np.maximum.accumulate(kn) if len(kn) else kn
    return np.searchsorted(km, t, side="right") - 1


def asof_value(kn: np.ndarray, ev: np.ndarray, v: np.ndarray, t: np.ndarray, stale_ms: int) -> np.ndarray:
    """Value of the latest row known at t, NaN if none or if its event time is older than stale_ms."""
    j = latest_known(kn, t)
    jj = np.maximum(j, 0)
    o = np.where(j >= 0, v[jj] if len(v) else np.nan, np.nan)
    if len(v):
        o[(j >= 0) & (t - ev[jj] > stale_ms)] = np.nan
    return o


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    r = rv / f
    return r - np.log(r) - 1.0


# ====================================================================== diary (own lines captured for the commit)
def diary(kind: str, title: str, body: str, hyps=(), tags=("posfac",)) -> dict:
    """ai_trader.research.diary.entry plus a copy of exactly the appended bytes (md per day, index.jsonl) under
    scratchpad/posfac/diary/, so the commit can append them to the HEAD blobs without sweeping other agents' lines."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    cap = guard(ROOT / "scratchpad" / "posfac" / "diary")
    cap.mkdir(parents=True, exist_ok=True)
    with md.open("rb") as f:
        f.seek(s_md)
        (cap / f"{md.name}.append").open("ab").write(f.read())
    with ix.open("rb") as f:
        f.seek(s_ix)
        (cap / "index.jsonl.append").open("ab").write(f.read())
    return row
