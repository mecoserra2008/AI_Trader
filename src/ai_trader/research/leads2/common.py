"""LEADS-2 shared pieces: paths, the write guard, frozen statistics (copied so a forward read cannot drift with another
module), JSON helpers and the diary wrapper. Registered: research/hypotheses_pending/LEADS2.yaml.

Never writes to data/lake. Derived data go to data/research/leads2/ (git-ignored).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "leads2"
ALPHA = 0.05
SEED = 20261229
CUT = datetime(2026, 7, 1, tzinfo=UTC)
DAY_MS = 86_400_000
H1_MS = 3_600_000
DAY_US = 86_400_000_000


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/leads2 (never data/lake)."""
    p = Path(p).resolve()
    out = OUT.resolve()
    if (out not in p.parents and p != out) or (ROOT / "data" / "lake").resolve() in p.parents:
        raise PermissionError(f"LEADS-2 writes only under {OUT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def save(name: str, obj: Any) -> Path:
    p = guard(OUT / name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1, default=str)
    return p


def load(name: str) -> Any:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


# ------------------------------------------------------------------ statistics (frozen copies)
def nw_t(x, lag: int) -> dict:
    """Mean, Newey-West t (Bartlett, fixed lag), n, one-sided p (> 0 and < 0) from Student-t(n-1). iid t if n < 10.
    Verbatim from untested1.common / fwdreg.common."""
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


def nw_lrv(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 2) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return v


def dm(d: np.ndarray, lag: int) -> dict:
    """DM on the mean of d (registered direction mean d > 0): NW variance, HLN correction with h = lag + 1, t(n - 1).
    Same as life.common.dm."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return {"n": n, "mean_d": float(d.mean()) if n else None, "t": None, "t_hln": None, "p_gt": None, "p_lt": None, "lag": lag}
    m = float(d.mean())
    se = math.sqrt(max(nw_lrv(d, lag), 1e-300) / n)
    t = m / se
    h = lag + 1
    k = (n + 1 - 2 * h + h * (h - 1) / n) / n
    th = t * math.sqrt(k) if k > 0 else t
    return {"n": n, "mean_d": m, "sd_d": float(d.std(ddof=1)), "se": se, "t": t, "t_hln": th,
            "p_gt": float(stats.t.sf(th, n - 1)), "p_lt": float(stats.t.cdf(th, n - 1)), "lag": lag}


def holm(p: dict) -> dict:
    items = sorted(((v if (v is not None and np.isfinite(v)) else 1.0, k) for k, v in p.items()))
    m = len(items)
    res, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        res[k] = run
    return res


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1.0 - (1.0 - float(p)) ** int(n))


def seg_verdict(est_ok: bool, p_reg, p_opp, est_opp: bool) -> str:
    """One-segment rule: supports iff the registered direction (and thresholds) with p_reg < ALPHA; contradicts iff the
    opposite direction with p_opp < ALPHA; else inconclusive."""
    if est_ok and p_reg is not None and np.isfinite(p_reg) and p_reg < ALPHA:
        return "supports"
    if est_opp and p_opp is not None and np.isfinite(p_opp) and p_opp < ALPHA:
        return "contradicts"
    return "inconclusive"


def ho_verdict(is_v: str, est_ok: bool, p_reg, p_opp, est_opp: bool) -> str:
    """STD rule, clean_holdout: supports needs IS supports + the same one-sided test; contradicts on its own."""
    v = seg_verdict(est_ok, p_reg, p_opp, est_opp)
    if v == "supports" and is_v != "supports":
        return "inconclusive"
    return v


def overall(is_v: str, ho_v: str) -> str:
    if is_v == "supports" and ho_v == "supports":
        return "supports"
    if "contradicts" in (is_v, ho_v):
        return "contradicts"
    return "inconclusive"


def diary(kind: str, title: str, body: str, hyps=(), tags=("LEADS2",)) -> dict:
    """Diary entry through ai_trader.research.diary; a copy goes to data/research/leads2/diary_rows.jsonl so the commit can
    stage exactly these lines."""
    from ai_trader.research import diary as D

    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with guard(OUT / "diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row
