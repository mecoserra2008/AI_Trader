"""DESKCAL shared definitions (block DESKCAL, research/hypotheses_pending/DESKCAL.yaml): start stamps, sample sizes,
backstops, the write guard, the read guards and the statistics (Newey-West t, Holm, Welch, Driscoll-Kraay OLS,
Poisson-binomial, interval score, split-conformal quantile, source hashes).

Frozen at registration. Never writes to data/lake, config/ or a desk loop. Every lake read is point in time
(research.frame.market_frame / Lake.read_asof at the read stamp).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "deskcal"
PKG = Path(__file__).resolve().parent
ALPHA = 0.05

# ------------------------------------------------------------------ registered stamps
# The registration commit is made before T0_PROC. No observation that enters a DCAL statistic is earlier than DCAL_FROM;
# no PROC sample id has a results row earlier than T0_PROC.
T0_PROC = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
DCAL_FROM = datetime(2027, 1, 1, 0, 0, tzinfo=UTC)

# ------------------------------------------------------------------ sample sizes, read dates, backstops
N = {
    "H-DCAL-1": {"blocked_days": 24, "taken_days": 24},
    "H-DCAL-2": {"1h": 1440, "24h": 60},
    "H-PROC-1": {"post_hoc_resolved": 40},
    "H-PROC-2": {"resolved": 300},
    "H-PROC-3": {"ids": 20},
    "H-PROC-4": {"low_power_ids": 40},
}
READ_DATE = {"H-DCAL-3": date(2027, 3, 3), "H-DCAL-4": date(2027, 7, 2)}
BACKSTOP = {"H-DCAL-1": date(2027, 12, 31), "H-DCAL-2": date(2028, 6, 30), "H-PROC-1": date(2027, 12, 31),
            "H-PROC-2": date(2027, 12, 31), "H-PROC-3": date(2027, 12, 31), "H-PROC-4": date(2027, 12, 31)}
MIN_AT_BACKSTOP = {"H-DCAL-1": {"blocked_days": 10, "taken_days": 10}, "H-DCAL-2": {"1h": 480, "24h": 20},
                   "H-PROC-1": {"post_hoc_resolved": 10, "pre_registered_resolved": 10}, "H-PROC-2": {"resolved": 100},
                   "H-PROC-3": {"ids": 10}, "H-PROC-4": {"low_power_ids": 15}}


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/deskcal (never data/lake)."""
    p = Path(p).resolve()
    out = OUT.resolve()
    if (out not in p.parents and p != out) or (ROOT / "data" / "lake").resolve() in p.parents:
        raise PermissionError(f"DESKCAL writes only under {OUT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def write_json(name: str, obj: Any) -> Path:
    p = guard(OUT / name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1, default=str)
    return p


def utc(s) -> datetime:
    if isinstance(s, datetime):
        return s if s.tzinfo else s.replace(tzinfo=UTC)
    d = datetime.fromisoformat(str(s))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def today_utc(today: date | None = None) -> date:
    return today or datetime.now(UTC).date()


def refuse(hid: str, msg: str) -> None:
    raise SystemExit(f"{hid}: the read refuses: {msg}")


def count_gate(hid: str, have: dict[str, int], today: date) -> dict[str, int]:
    """The stopping rule for count-based reads. Returns the registered sizes once every count is reached; at or after the
    backstop, what exists if every count is >= its backstop minimum (flag backstop_read). Otherwise refuses (no statistic
    is computed or returned)."""
    need = N[hid]
    if all(have.get(k, 0) >= v for k, v in need.items()):
        return dict(need)
    if today >= BACKSTOP[hid]:
        mins = MIN_AT_BACKSTOP[hid]
        if all(have.get(k, 0) >= v for k, v in mins.items()):
            return {k: have.get(k, 0) for k in need}
        refuse(hid, f"backstop {BACKSTOP[hid]} reached with {have} below the minimum {mins}; the id closes unread")
    refuse(hid, f"{have} of {need} required units so far (backstop {BACKSTOP[hid]})")
    return dict(need)  # unreachable


def date_gate(hid: str, today: date) -> None:
    if today < READ_DATE[hid]:
        refuse(hid, f"the registered read date is {READ_DATE[hid]} (today {today})")


def src_hash(obj) -> str:
    """sha256[:16] of a function's / class's source (pins imported code the read depends on)."""
    return hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()[:16]


def file_sha(p: Path, n: int | None = None) -> str:
    b = Path(p).read_bytes()
    return hashlib.sha256(b if n is None else b[:n]).hexdigest()


def check_pins(hid: str, got: dict[str, str], want: dict[str, str]) -> dict:
    bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    if bad:
        refuse(hid, f"pinned code / data changed since registration (the read ends; a new id is needed): {bad}")
    return {"ok": True, "checked": len(want)}


# ------------------------------------------------------------------ statistics
def nw_t(x, lag: int) -> dict:
    """Mean, Newey-West t (Bartlett, fixed lag), n, one-sided p (> 0 and < 0) from Student-t(n-1). iid t if n < 10.
    (verbatim from research.fwdreg.common.nw_t)"""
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


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((k, v) for k, v in p.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def seg_verdict(est: float, p_right: float, p_wrong: float, sign: int) -> str:
    """supports iff the registered sign with one-sided p < 0.05; contradicts iff the opposite sign with one-sided p
    (opposite direction) < 0.05; else inconclusive."""
    if est is None or not np.isfinite(est):
        return "inconclusive"
    if sign * est > 0 and p_right < ALPHA:
        return "supports"
    if sign * est < 0 and p_wrong < ALPHA:
        return "contradicts"
    return "inconclusive"


def welch(a, b) -> dict:
    """Welch two-sample t of mean(a) - mean(b); one-sided p for < 0 and > 0 with Welch-Satterthwaite df."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return {"diff": float("nan"), "t": float("nan"), "df": float("nan"), "p_lt": float("nan"), "p_gt": float("nan"), "na": na, "nb": nb}
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb)
    d = float(a.mean() - b.mean())
    t = d / se if se > 0 else float("nan")
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)) if (va + vb) > 0 else float("nan")
    return {"diff": d, "mean_a": float(a.mean()), "mean_b": float(b.mean()), "se": se, "t": t, "df": df,
            "p_lt": float(stats.t.cdf(t, df)), "p_gt": float(stats.t.sf(t, df)), "na": na, "nb": nb}


def dk_ols(y, X, t_index, lag: int) -> dict:
    """Pooled OLS (X includes the intercept column) with Driscoll-Kraay covariance: scores summed within each time period
    (cross-sectional dependence), then Bartlett / Newey-West over the time-ordered period sums with a fixed lag."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    t_index = np.asarray(t_index)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, t_index = y[ok], X[ok], t_index[ok]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    periods, inv = np.unique(t_index, return_inverse=True)
    T = len(periods)
    h = np.zeros((T, k))
    np.add.at(h, inv, X * e[:, None])
    S = h.T @ h
    for j in range(1, min(lag, T - 1) + 1):
        G = h[j:].T @ h[:-j]
        S += (1 - j / (lag + 1)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    return {"beta": b, "cov": cov, "n": int(n), "T": int(T)}


def poisson_binomial_pmf(p) -> np.ndarray:
    """Exact pmf of the number of successes of independent Bernoulli(p_i) (dynamic programming)."""
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for q in p:
        pmf[1:] = pmf[1:] * (1 - q) + pmf[:-1] * q
        pmf[0] *= 1 - q
    return pmf


def interval_score(lo: float, hi: float, y: float, alpha: float) -> float:
    """Gneiting-Raftery interval score of the central (1 - alpha) interval [lo, hi] at outcome y (lower is better)."""
    return (hi - lo) + (2 / alpha) * max(lo - y, 0.0) + (2 / alpha) * max(y - hi, 0.0)


def conformal_quantile(scores, level: float) -> float:
    """Split-conformal quantile: the ceil((n + 1) level)-th smallest score (inf when that rank exceeds n)."""
    s = np.sort(np.asarray(scores, float)[np.isfinite(scores)])
    n = len(s)
    k = math.ceil((n + 1) * level)
    return float(s[k - 1]) if 1 <= k <= n else float("inf")


def sidak(p: float, n: int) -> float:
    return float(1 - (1 - p) ** n) if p is not None and np.isfinite(p) else float("nan")


def ledger_n(label: str) -> dict:
    """Trial counts at the read (information only, no effect on a verdict)."""
    from ai_trader.research import ledger

    fam = ledger.family_of(label)
    return {"family": fam, "n_family": ledger.n_trials(fam), "n_program": ledger.n_trials(ledger.PROGRAM)}
