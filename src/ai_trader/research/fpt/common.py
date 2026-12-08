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


HO_END = datetime(2026, 12, 6, tzinfo=UTC)  # registered: clean_holdout origins with t + 24 h <= this
HO_END_US = int(HO_END.timestamp() * 1_000_000)


def build_panel_holdout() -> Path:
    """STAGE B ONLY. Rebuild the NNX panel (research/nnx_data.py, snapshot 2026-12-04 22:40, the same code and as-of that
    produced NNE's panels) into FPT's own cache, keep the row inputs / desk sigma for hours >= cutoff - 1 h in
    cache/panel_ho.npz (X float16 like the in-sample panel), and delete the full build. Targets Z are not kept."""
    import shutil

    from ai_trader.research import nnx_data as D

    out = sub("cache") / "panel_ho.npz"
    if out.is_file():
        return out
    tmp = sub("cache") / "nnx_build"
    old = D.cache
    D.cache = lambda: (tmp.mkdir(parents=True, exist_ok=True), tmp)[1]
    try:
        P = D.build()
    finally:
        D.cache = old
    ts = P["ts"]
    a = int(np.searchsorted(ts, CUT - HOUR))
    keep = {"ts": ts[a:], "symbols": P["symbols"], "features": P["features"], "sector": P["sector"],
            "X": P["X"][a:].astype(np.float16), "M": P["M"][a:], "s": P["s"][a:], "lfac": P["lfac"][a:],
            "present": P["present"][a:], "cell": P["cell"][a:]}
    del P
    np.savez(out, **keep)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def load_panel_holdout(keys: tuple[str, ...]) -> dict:
    """STAGE B ONLY. FPT's holdout panel slice (hours from 1 h before the cutoff = bar t-1 of the first holdout origin)."""
    d = np.load(build_panel_holdout(), allow_pickle=False)
    ts = d["ts"]
    a = int(np.searchsorted(ts, CUT - HOUR))
    T = len(ts)
    out = {}
    for k in keys:
        v = d[k]
        out[k] = v[a:] if (isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == T and k != "symbols") else v
    return out


def log_holdout_access(purpose: str) -> None:
    p = sub("sealed") / "holdout_access.jsonl"
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"ts": utc_now(), "purpose": purpose}) + "\n")


def holdout_origin(ts_us) -> np.ndarray:
    t = np.asarray(ts_us, dtype=np.int64)
    return (t >= CUT) & (t + 24 * HOUR <= HO_END_US)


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


# ------------------------------------------------------------------ LORD++ after amendment A1 (2026-12-07)


def _validity():
    from ai_trader.research.nne import validity as V

    return V


class ChronoStream(_validity().FDRStream):
    """The FPT LORD++ stream after amendment A1b: a later generation's ids are tested in their own registration order (they
    may precede untested ids of an earlier generation), and alpha_t is computed over the tested p-values in CHRONOLOGICAL
    test order (the order of the test events in the file). For every test made before the amendment this equals the
    registration order the plain FDRStream used."""

    def test(self, hid: str, p: float) -> dict:
        if not (0.0 <= p <= 1.0):
            raise ValueError("p must be in [0, 1]")
        rows = self._rows()
        reg = [r for r in rows if r["ev"] == "register"]
        ids = [r["id"] for r in reg]
        tested = [r for r in rows if r["ev"] == "test"]
        done = {r["id"] for r in tested}
        if hid not in ids or hid in done:
            raise ValueError(f"{hid}: not registered or already tested")
        gen = {r["id"]: int(r.get("generation", 1)) for r in reg}
        before = [i for i in ids[: ids.index(hid)] if gen[i] == gen[hid]]
        missing = [i for i in before if i not in done]
        if missing:
            raise ValueError(f"stream order: {missing[0]} (generation {gen[hid]}) must be tested before {hid}")
        alphas, rej = _validity().lord_pp([r["p"] for r in tested] + [float(p)], self.q)
        ev = {"ev": "test", "id": hid, "p": float(p), "alpha_t": alphas[-1], "reject": rej[-1], "ts": utc_now(), "order": "chrono-A1"}
        self._append(ev)
        return ev
