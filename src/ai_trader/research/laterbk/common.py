"""LATERBK common helpers: output guard, the 3a-bar window statistic and the IP-1 power of a window read.

Outputs go to data/research/laterbk/ only (guarded). Nothing is downloaded; no lake write.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "laterbk"
SEED = 20270102
W0, W1 = "2027-01-01", "2027-06-30"          # calendar 2027 H1 (inclusive)
HAIRCUT = 0.5                                 # DCHK22 default power haircut


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s:
        raise PermissionError("never write to the lake or raw")
    if "/data/research/laterbk/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/laterbk/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1) + "\n", encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def nw_t(x: np.ndarray, lag: int) -> float:
    """Bartlett NW t of the mean (the same formula as bookx.book.nw_t / carryx.xs.nw_t)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan")
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def p_one(t: float, n: int) -> float:
    return float(1 - sst.t.cdf(t, max(n - 1, 1))) if np.isfinite(t) else float("nan")


def passes(x: np.ndarray, lag: int, alpha: float) -> bool:
    """The registered bar on a window: mean > 0 and one-sided NW p < alpha."""
    x = np.asarray(x, float)
    if len(x) < 20 or not (x.mean() > 0):
        return False
    t = nw_t(x, lag)
    return bool(np.isfinite(t) and p_one(t, len(x)) < alpha)


def sb_index(n_src: int, n_out: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap (Politis-Romano) index of length n_out drawn from a source of length n_src."""
    idx = np.empty(n_out, dtype=np.int64)
    i = int(rng.integers(n_src))
    p = 1.0 / block
    for k in range(n_out):
        if k > 0:
            i = int(rng.integers(n_src)) if rng.random() < p else (i + 1) % n_src
        idx[k] = i
    return idx


def power(x_is: np.ndarray, n_win: int, lag: int, alpha: float, reps: int = 2000, block: float = 20.0, seed: int = SEED) -> dict:
    """IP-1 power of a window read: share of n_win-day stationary-bootstrap windows drawn from the IS stream (true effect =
    the IS effect) that pass the registered bar; `false_pass` = the same on the demeaned stream (the line's size)."""
    x = np.asarray(x_is, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    xc = x - x.mean()
    hit = fp = 0
    for _ in range(reps):
        ix = sb_index(len(x), n_win, block, rng)
        hit += passes(x[ix], lag, alpha)
        fp += passes(xc[ix], lag, alpha)
    raw = hit / reps
    return {"n_win": n_win, "reps": reps, "block": block, "lag": lag, "alpha": alpha, "power_raw": raw,
            "power_haircut": raw * HAIRCUT, "false_pass": fp / reps}
