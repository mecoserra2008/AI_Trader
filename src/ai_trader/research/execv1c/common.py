"""EXECV1C shared definitions (registered block EXECV1C, research/hypotheses_pending/EXECV1C.yaml).

Pure functions: fill models (F5 on 5m OHLC, F3 on flow_3s), the R and daily mark-to-market with the fixed (official peg)
sizing denominator, cluster-robust t. No file or network IO here except `paths`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "execv1c"
SCRATCH = ROOT / "scratchpad" / "execv1c"

COINS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
TICK = {"BTCUSDT": 0.1, "ETHUSDT": 0.01, "AVAXUSDT": 0.001, "SOLUSDT": 0.01, "ENAUSDT": 0.00001, "SUIUSDT": 0.0001}
H4 = 14_400_000
M5 = 300_000
S3 = 3_000
CUT_MS = 1_782_864_000_000          # 2026-07-01 00:00 UTC
START_MS = 1_640_995_200_000        # 2022-01-01 00:00 UTC (5m model start)
END_DAY = "2026-12-12"

# official cost constants (config/risk.yaml VIP0 + paper_entry.slip_bps; stress.Costs defaults)
MAKER_BP = 2.0 + 1.3
TAKER_BP = 5.5 + 2.0
BUDGET_BP = MAKER_BP + TAKER_BP      # official peg sizing budget (stress.base_budget for kind 'peg')
STOP_K = 4.0
THETA = 0.30

T_GRID = (5, 15, 60)
OFFSETS_BP = (0.0, 2.0, 5.0)
F3_T = (1, 5, 15, 60)
F3_K = (0, 1, 3)
MARK_H = (1, 4, 24)


@dataclass(frozen=True)
class Policy:
    name: str
    entry: str            # official | taker | chase | skip
    exit: str             # taker | chase
    T: int = 0


POLICIES = {
    "OFFICIAL": Policy("OFFICIAL", "official", "taker"),
    "TAKER": Policy("TAKER", "taker", "taker"),
    **{f"CHASE_{t}": Policy(f"CHASE_{t}", "chase", "chase", t) for t in T_GRID},
    **{f"SKIP_{t}": Policy(f"SKIP_{t}", "skip", "chase", t) for t in T_GRID},
}
# POST HOC, EXPLORATORY (not registered; added after the Stage 1 decomposition showed maker exits losing in-sample): maker
# entries with a taker chase, taker signal exits = the paper book's design. No verdict; reported as exploratory only.
EXPLORATORY = {f"CHASE_{t}_ENTRY": Policy(f"CHASE_{t}_ENTRY", "chase", "taker", t) for t in (15, 60)}
CANDIDATES = ("TAKER",) + tuple(f"CHASE_{t}" for t in T_GRID) + tuple(f"SKIP_{t}" for t in T_GRID)


# ====================================================================== F5: 5m OHLC fill model
def window(m5: dict, ms: int, T: int) -> tuple[int, int] | None:
    """Index range [i0, i0 + nb) of the 5m bars covering [ms, ms + T min), or None if any bar is missing."""
    ts = m5["ts"]
    i0 = int(np.searchsorted(ts, ms, side="left"))
    nb = int(round(T / 5))
    if i0 + nb > len(ts) or ts[i0] != ms or ts[i0 + nb - 1] != ms + (nb - 1) * M5:
        return None
    return i0, nb


def f5_fill(m5: dict, ms: int, buy: bool, px: float, T: int, offset_bp: float = 0.0, rule: str = "through") -> tuple[bool, int, float, int] | None:
    """Limit `offset_bp` deeper than px (buy below / sell above). rule 'through': a bar trades 1 bp through the limit (WS16);
    'touch': a bar reaches it. Returns (filled, first fill bar offset or -1, chase price = close of the last bar,
    chase ms = ms + T min) or None if the window is not covered."""
    w = window(m5, ms, T)
    if w is None:
        return None
    i0, nb = w
    lo, hi = m5["lo"][i0:i0 + nb], m5["hi"][i0:i0 + nb]
    lim = px * (1 - offset_bp / 1e4) if buy else px * (1 + offset_bp / 1e4)
    eps = 1e-4 if rule == "through" else 0.0
    hit = (lo <= lim * (1 - eps)) if buy else (hi >= lim * (1 + eps))
    j = int(np.argmax(hit)) if hit.any() else -1
    return bool(j >= 0), j, float(m5["c"][i0 + nb - 1]), int(ms + nb * M5)


def f5_exit(m5: dict, ms: int, pos: int, px: float, stop: float, T: int) -> tuple[str, float, int] | None:
    """Exit limit at px for a position `pos` while the stop rests: per 5m bar, stop first (worst case), then the limit
    (1 bp trade-through). Returns (kind, price, ms) with kind 'stop' | 'maker' | 'chase', or None if not covered."""
    w = window(m5, ms, T)
    if w is None:
        return None
    i0, nb = w
    for j in range(nb):
        lo, hi, t0 = m5["lo"][i0 + j], m5["hi"][i0 + j], int(m5["ts"][i0 + j])
        if (pos > 0 and lo <= stop) or (pos < 0 and hi >= stop):
            return "stop", float(stop), t0 + M5
        if (pos > 0 and hi >= px * (1 + 1e-4)) or (pos < 0 and lo <= px * (1 - 1e-4)):
            return "maker", float(px), t0 + M5
    return "chase", float(m5["c"][i0 + nb - 1]), int(ms + nb * M5)


# ====================================================================== F3: flow_3s touch-level fill model
def touch(mid: float, spread_bps: float, tick: float) -> tuple[float, float]:
    """(best bid, best ask) from the candle-close mid and the TWA spread, on the tick grid."""
    hs = max(spread_bps, 0.0) / 2e4
    bid = round(mid * (1 - hs) / tick) * tick
    ask = round(mid * (1 + hs) / tick) * tick
    if ask - bid < tick * 0.5:          # TWA spread below one tick: the touch straddles the mid
        bid = math.floor(mid / tick + 1e-6) * tick
        ask = bid + tick
    return bid, ask


def f3_fill(lo: np.ndarray, hi: np.ndarray, buy: bool, lim: float, tick: float, strict: bool = True) -> int:
    """First index of a 3 s candle that prints through (strict) or at the limit; -1 if none. NaN lows/highs never fill."""
    e = tick * 1e-6
    with np.errstate(invalid="ignore"):
        hit = (lo < lim - e) if (buy and strict) else (lo <= lim + e) if buy else (hi > lim + e) if strict else (hi >= lim - e)
    hit = np.nan_to_num(hit.astype(float)) > 0
    return int(np.argmax(hit)) if hit.any() else -1


def f3_repeg(lo: np.ndarray, hi: np.ndarray, mid: np.ndarray, spread: np.ndarray, buy: bool, tick: float, bid0: float, ask0: float) -> tuple[int, float]:
    """Limit re-pegged to the touch each 3 s (the touch of the previous candle close); first strict trade-through.
    Candle j uses the touch at the close of candle j - 1 (bid0 / ask0 for j = 0). Returns (index, fill price) or (-1, nan)."""
    n = len(lo)
    for j in range(n):
        if j == 0:
            lim = bid0 if buy else ask0
        else:
            if not (np.isfinite(mid[j - 1]) and np.isfinite(spread[j - 1])):
                continue
            b, a = touch(float(mid[j - 1]), float(spread[j - 1]), tick)
            lim = b if buy else a
        x = lo[j] if buy else hi[j]
        if np.isfinite(x) and ((buy and x < lim - tick * 1e-6) or ((not buy) and x > lim + tick * 1e-6)):
            return j, float(lim)
    return -1, float("nan")


# ====================================================================== R and mark-to-market (fixed official denominator)
def den(e: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.abs(e - s) + e * BUDGET_BP / 1e4


def r_net(side, e, s, x, c_in_bp, c_out_bp, funding) -> np.ndarray:
    """(side (x - e) - c_in e - c_out x - f e) / den, den = the official peg sizing budget (stress.r_net for kind 'peg')."""
    side, e, s, x = (np.asarray(v, float) for v in (side, e, s, x))
    ci, co = np.asarray(c_in_bp, float) / 1e4, np.asarray(c_out_bp, float) / 1e4
    f = np.nan_to_num(np.asarray(funding, float))
    return (side * (x - e) - ci * e - co * x - f * e) / den(e, s)


def day_of(ms: np.ndarray) -> np.ndarray:
    """UTC day of the instant just before ms (a 00:00 boundary belongs to the day before; port_study._day)."""
    return ((np.asarray(ms, np.int64) - 1) // 86_400_000).astype(np.int64)


def mtm(entry_ms, exit_ms, side, e, s, x, rn, mid_ms: np.ndarray, mid_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """port_study.mtm with the fixed denominator: daily R increments per trade (00:00 UTC marks), costs + funding on the
    exit day; per trade the increments sum to rn."""
    days, vals = [], []
    dn = den(np.asarray(e, float), np.asarray(s, float))
    for i in range(len(rn)):
        a = int(np.searchsorted(mid_ms, entry_ms[i], "right"))
        b = int(np.searchsorted(mid_ms, exit_ms[i], "left"))
        px = np.r_[e[i], mid_px[a:b], x[i]]
        inc = side[i] * np.diff(px) / dn[i]
        dd = np.r_[day_of(mid_ms[a:b]), day_of(np.array([exit_ms[i]]))]
        inc[-1] += rn[i] - side[i] * (x[i] - e[i]) / dn[i]
        days.append(dd)
        vals.append(inc)
    if not days:
        return np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(days), np.concatenate(vals)


# ====================================================================== statistics
def cr1(x: np.ndarray, g: np.ndarray) -> dict:
    """Mean with a CR1 cluster-robust SE (clusters g), Student-t with G - 1 df; one-sided p for mean > 0."""
    from scipy import stats

    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, g = x[ok], np.asarray(g)[ok]
    n = len(x)
    if n < 3:
        return {"n": int(n), "mean": float(x.mean()) if n else None}
    m = float(x.mean())
    u = x - m
    _, inv = np.unique(g, return_inverse=True)
    sg = np.bincount(inv, weights=u)
    G = len(sg)
    v = (G / (G - 1)) * ((n - 1) / (n - 1)) * float((sg ** 2).sum()) / n ** 2 if G > 1 else float("nan")
    se = math.sqrt(v) if v > 0 else float("nan")
    t = m / se if se and np.isfinite(se) and se > 0 else float("nan")
    p = float(stats.t.sf(t, G - 1)) if np.isfinite(t) else float("nan")
    return {"n": int(n), "clusters": int(G), "mean": m, "se": se, "t": t, "p_one": p,
            "ci90": [m - stats.t.ppf(0.95, max(G - 1, 1)) * se, m + stats.t.ppf(0.95, max(G - 1, 1)) * se] if np.isfinite(se) else None}


def cr1_diff(x1: np.ndarray, g1: np.ndarray, x0: np.ndarray, g0: np.ndarray) -> dict:
    """mean(x1) - mean(x0) with cluster-robust SEs per group (clusters may be shared; treated as independent groups,
    Welch-type), Student-t with min(G1, G0) - 1 df; one-sided p for difference > 0."""
    from scipy import stats

    a, b = cr1(x1, g1), cr1(x0, g0)
    if a.get("se") is None or b.get("se") is None or not (np.isfinite(a["se"]) and np.isfinite(b["se"])):
        return {"diff": (a.get("mean") or 0) - (b.get("mean") or 0) if a.get("mean") is not None and b.get("mean") is not None else None,
                "n1": a["n"], "n0": b["n"]}
    d = a["mean"] - b["mean"]
    se = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
    df = max(min(a["clusters"], b["clusters"]) - 1, 1)
    t = d / se if se > 0 else float("nan")
    return {"diff": d, "se": se, "t": t, "df": df, "p_one": float(stats.t.sf(t, df)), "n1": a["n"], "n0": b["n"],
            "mean1": a["mean"], "mean0": b["mean"]}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def clopper_pearson(k: int, n: int, a: float = 0.05) -> list[float] | None:
    from scipy import stats

    if n == 0:
        return None
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]
