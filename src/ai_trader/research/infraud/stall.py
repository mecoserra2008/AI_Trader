"""MEC-COL-STALL estimators (pure; unit-tested in tests/test_infraud.py). Minute grid, one row per symbol.

Definitions (frozen with the premise D-INFRAUD-P):
- silent minute of symbol s: no flow_1m row, or a row with book_updates == 0 and n_buy + n_sell == 0;
- a stall pair at minute m: m and m + 1 both silent and both eligible (a run of >= 2 consecutive silent minutes starts at
  or before m; on the minute grid this is a lower bound for 2-3 minute silences of the 3 s candles, exact from 3 min);
- a symbol-hour is an event iff a stall pair starts at one of its 60 minutes (a run straddling the hour's end counts for
  the hour it starts in); it is eligible iff all of its 60 minutes are eligible.
- part statistic: share of eligible symbol-hours that are events; symbol-day cluster bootstrap (B 2,000), lb95 / ub95 =
  5th / 95th percentile; p = (1 + #draws <= bar) / (B + 1); analytic companion: CR1 symbol-day t of the share against the
  bar with t(G - 1) and the design effect."""

from __future__ import annotations

import math

import numpy as np

BAR = 0.005          # H0: share <= 0.5 %
POINT = 0.01         # pre-stated point share (1.0 %), used for power only
N_BOOT = 2000
SEED = 20261229
MIN_UNITS, MIN_DAYS = 2000, 10      # gate per part


def silent(row: np.ndarray, act: np.ndarray) -> np.ndarray:
    """[symbols x minutes] bool: no row, or a row with no trade and no book update."""
    return ~np.asarray(row, bool) | ~np.asarray(act, bool)


def stall_pairs(sil: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """[symbols x minutes] bool: minute m and m + 1 silent and eligible (the last minute has no pair)."""
    s = np.asarray(sil, bool) & np.asarray(elig, bool)
    out = np.zeros_like(s)
    out[:, :-1] = s[:, :-1] & s[:, 1:]
    return out


def hourly(pairs: np.ndarray, elig: np.ndarray, minute0_ms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per symbol-hour: (event, eligible, hour start ms). The minute grid must start on an hour (minute0_ms % 3.6e6 == 0)
    and is truncated to whole hours."""
    if minute0_ms % 3_600_000:
        raise ValueError("grid must start on an hour")
    S, M = np.shape(pairs)
    H = M // 60
    p = np.asarray(pairs, bool)[:, :H * 60].reshape(S, H, 60)
    e = np.asarray(elig, bool)[:, :H * 60].reshape(S, H, 60)
    hours = minute0_ms + 3_600_000 * np.arange(H, dtype=np.int64)
    return p.any(axis=2), e.all(axis=2), hours


def run_lengths(sil_elig_row: np.ndarray) -> list[int]:
    """Lengths of runs of True in one boolean row."""
    x = np.r_[False, np.asarray(sil_elig_row, bool), False].astype(np.int8)
    d = np.diff(x)
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return (en - st).tolist()


def cluster_sums(y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per cluster: (events, units)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = int(inv.max() + 1) if len(inv) else 0
    return np.bincount(inv, weights=np.asarray(y, float), minlength=G), np.bincount(inv, minlength=G).astype(float)


def boot_share(e: np.ndarray, n: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap of sum(e) / sum(n): clusters drawn with replacement (multinomial counts)."""
    G = len(n)
    if G == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(G, size=G), minlength=G)
        den = float(w @ n)
        out[b] = float(w @ e) / den if den > 0 else np.nan
    return out


def cr1_share(e: np.ndarray, n: np.ndarray, bar: float = BAR) -> dict:
    """Analytic companion: share = E / N, CR1 cluster SE, t = (share - bar) / SE, one-sided p (share > bar) with t(G - 1);
    design effect = SE^2 / (share (1 - share) / N)."""
    from scipy.stats import t as tt

    G, N = len(n), float(np.sum(n))
    if G < 2 or N <= 0:
        return {"share": None, "se": None, "t": None, "p_gt": None, "p_lt": None, "G": G, "N": N, "deff": None}
    m = float(np.sum(e)) / N
    r = np.asarray(e, float) - m * np.asarray(n, float)
    se = math.sqrt(G / (G - 1) * float(np.sum(r * r))) / N
    tv = (m - bar) / se if se > 0 else (math.inf if m > bar else (-math.inf if m < bar else 0.0))
    df = G - 1
    b = m * (1 - m) / N
    return {"share": m, "se": se, "t": tv, "p_gt": float(tt.sf(tv, df)), "p_lt": float(tt.cdf(tv, df)), "G": G, "N": N,
            "deff": (se * se) / b if b > 0 else None}


def share_cell(y: np.ndarray, groups: np.ndarray, days: np.ndarray, seed: int, bar: float = BAR,
               min_units: int = MIN_UNITS, min_days: int = MIN_DAYS) -> dict:
    """One part: gate (>= min_units eligible symbol-hours on >= min_days days); pass iff gate, lb95 > bar and the bootstrap
    p < 0.05; fail iff gate and ub95 < bar."""
    y = np.asarray(y, float)
    n, nd = len(y), int(len(np.unique(np.asarray(days)))) if len(y) else 0
    r = {"n": n, "events": int(y.sum()), "days": nd, "share": float(y.mean()) if n else None, "gate_ok": n >= min_units and nd >= min_days}
    e, u = cluster_sums(y, groups) if n else (np.array([]), np.array([]))
    r["clusters"] = len(u)
    if not r["gate_ok"]:
        r.update({"pass": False, "fail": False, "p": 1.0, "p_contra": 1.0, "p_an": 1.0, "lb95": None, "ub95": None})
        return r
    d = boot_share(e, u, N_BOOT, seed)
    d = d[np.isfinite(d)]
    r["lb95"], r["ub95"] = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))
    r["boot_sd"] = float(np.std(d))
    r["p"] = float((1 + np.sum(d <= bar)) / (1 + len(d)))
    r["p_contra"] = float((1 + np.sum(d >= bar)) / (1 + len(d)))
    an = cr1_share(e, u, bar)
    r["analytic"] = an
    r["p_an"] = an["p_gt"] if an["p_gt"] is not None else 1.0
    r["pass"] = bool(r["lb95"] > bar and r["p"] < 0.05)
    r["fail"] = bool(r["ub95"] < bar)
    return r


def two_seg(pass_a: bool, fail_a: bool, pass_b: bool, fail_b: bool) -> tuple[str, str, str]:
    """Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes, contradicts
    iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive."""
    a = "supports" if pass_a else ("contradicts" if fail_a else "inconclusive")
    b = "supports" if (pass_a and pass_b) else ("contradicts" if fail_b else "inconclusive")
    o = "supports" if (a == "supports" and b == "supports") else ("contradicts" if "contradicts" in (a, b) else "inconclusive")
    return a, b, o


def power(n_units: float, deff: float, point: float = POINT, bar: float = BAR, z: float = 1.6449) -> float:
    """P(lb95 > bar) at a true share `point`, normal approximation with SE = sqrt(point (1 - point) deff / n)."""
    from scipy.stats import norm

    if n_units <= 0:
        return 0.0
    se = math.sqrt(point * (1 - point) * deff / n_units)
    return float(norm.sf(z - (point - bar) / se))
