"""FPT shared constants, paths, the sealed in-sample panel and small statistics helpers.

Point in time. The decision time t is the OPEN of hour bar t; everything known at t is from bars <= t-1 (the NNX panel
convention). The reference price is C_{t-1} (close of bar t-1). The desk's sigma forecast for a window of h hours is
    sig_h(t) = s_t * sqrt(h * exp(lfac_h(t)))          (h = 1, 4, 24; s_t = desk robust sigma of bar t-1 per hour,
                                                        lfac_h = log hour-of-week variance factor over the next h hours)
and for the 15-minute window sig_15m = s_t * sqrt(0.25 * exp(lfac_1)). These are the inputs of NNX's B0 baseline and are
read from NNE's sealed in-sample panel (data/research/nne/cache/panel_is.npz, read only; never written by FPT).

Segments. llm_in_sample = origins with t + 24 h <= 2026-07-01 00:00 UTC (the strict NNE rule for every horizon).
Stage 0 never reads a bar at or after the cutoff.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.nne.validity import CUT, DAY, HOUR, KNOWLEDGE_CUTOFF  # noqa: F401  (re-exported)

K = (0.5, 1.0, 1.5, 2.0, 3.0)  # barrier multiples of sig_h
H_HOURS = (1, 4, 24)  # hourly-tier windows (t, t+h]
H_FINE_MIN = (15, 60, 240, 1440)  # fine-tier windows in minutes
GRID_H = (1, 2, 4, 8, 12, 24)  # hazard interval right ends on the hourly tier (hours)
GRID_FINE_MIN = (15, 60, 120, 240, 480, 720, 1440)  # with the 15-min interval on the fine tier
SIDES = ("up", "dn")
EXCLUDED = frozenset({"SPYUSDT"})


def root() -> Path:
    from ai_trader.core.config import load

    p = load().root / "data" / "research" / "fpt"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sub(name: str) -> Path:
    p = root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def nne_panel_path() -> Path:
    from ai_trader.core.config import load

    return load().root / "data" / "research" / "nne" / "cache" / "panel_is.npz"


def load_panel_is(keys: tuple[str, ...] = ("ts", "symbols", "s", "lfac", "present", "cell")) -> dict:
    """Read-only load of NNE's sealed in-sample panel (only the requested arrays). Raises if any hour is at/after CUT."""
    d = np.load(nne_panel_path(), allow_pickle=False)
    out = {k: d[k] for k in keys}
    ts = d["ts"] if "ts" not in out else out["ts"]
    if int(np.asarray(ts).max()) >= CUT:
        raise PermissionError("panel_is holds hours at/after the cutoff: refusing (FPT stage 0 is in-sample only)")
    return out


def insample_origin(ts_us) -> np.ndarray:
    """t + 24 h <= cutoff (every horizon's label closed before the knowledge cutoff)."""
    return np.asarray(ts_us, dtype=np.int64) + 24 * HOUR <= CUT


def sig_h(s: np.ndarray, lfac: np.ndarray, h: float) -> np.ndarray:
    """Desk sigma of the log return over the next h hours (h in {0.25, 1, 4, 24}); lfac is (..., 3) for 1/4/24 h."""
    j = {0.25: 0, 1: 0, 4: 1, 24: 2}[h]
    return s * np.sqrt(h * np.exp(lfac[..., j].astype(np.float64)))


def dt_utc(us: int) -> datetime:
    return datetime.fromtimestamp(us / 1e6, tz=UTC)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ------------------------------------------------------------------ statistics


def nw_mean(x, lag: int = 5) -> dict:
    """Mean, Newey-West (Bartlett) standard error and t of a daily series (NaNs dropped)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "n": n}
    m = float(x.mean())
    e = x - m
    v = float(e @ e) / n
    for L in range(1, min(lag, n - 1) + 1):
        w = 1 - L / (lag + 1)
        v += 2 * w * float(e[L:] @ e[:-L]) / n
    se = math.sqrt(max(v, 0.0) / n)
    return {"mean": m, "se": se, "t": m / se if se > 0 else float("nan"), "n": n}


def daily_mean(values: np.ndarray, ts_us: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Per-UTC-day mean of a row-level series (rows with NaN skipped); returns the vector of day means (sorted days)."""
    v = np.asarray(values, dtype=float)
    d = np.asarray(ts_us, dtype=np.int64) // DAY
    ok = np.isfinite(v)
    if weights is not None:
        ok &= np.asarray(weights) > 0
    d, v = d[ok], v[ok]
    if not len(d):
        return np.array([])
    u, inv = np.unique(d, return_inverse=True)
    s = np.bincount(inv, weights=v, minlength=len(u))
    c = np.bincount(inv, minlength=len(u))
    return s / np.maximum(c, 1)


def logloss(p: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_js), encoding="utf-8", newline="\n")


def _js(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
