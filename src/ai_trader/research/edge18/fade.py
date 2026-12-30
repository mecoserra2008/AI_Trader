"""MNT-WICKFADE-BTC: the fill rule, the P&L and the statistic (frozen at the premise commit).

Units. MEC-WICK-XR's origins, unchanged (redata.wick.origins on the lake's Bybit BTCUSDT last-price 5m grid with the house
sigma_1h from redata.wick.sigma_1h): every top-of-hour origin o with a finite robust_bc sigma and a complete 24 h + 30 min
path; E = the 1h close at o; stop levels E exp(-/+ k sigma), k = 4 (arm 2.5).

Order. At o a post-only limit rests LIMIT_TICKS tick beyond the stop level for 24 h (288 bars): a BUY limit at
P_lim = stop_long - 1 tick, a SELL limit at P_lim = stop_short + 1 tick (in log units: tick / E). Fill: the first path bar
f whose low <= P_lim - 1 tick (long) / high >= P_lim + 1 tick (short): a 1-tick trade-through, so a touch never fills.
Fill price = P_lim (maker). Exit: the close of bar f + OUT_BAR (15 min after the fill bar closes) as taker.
Net per fill as a simple return on the entry notional (dollar P&L, labelled): long x - 1, short 1 - x, x = C_exit / P_lim,
minus maker_bp (entry) and taker_bp x x (exit). Reported in bp. No spread or slippage is added at the exit (the 5m close is a
last trade price; disclosed). Cluster = the UTC day of the fill bar.

Statistic per era (origins assigned to eras by redata.wick.era_mask, MEC-WICK-XR's rule): mean net over fills; day-cluster
bootstrap of the pooled mean (redata.common.cluster_share_boot, B 2,000); lb90 / ub90 = the 5th / 95th percentiles (the
two-sided 90 % interval). Rule: supports iff mean > 0 and lb90 > 0; contradicts iff ub90 < 0; else inconclusive.
p_boot = (1 + #{draws <= 0}) / (1 + B).
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view as swv

from ai_trader.research.edge18 import common as C


# ============================================================================ data
def bars_5m(symbol: str = "BTCUSDT", venue: str = "bybit", as_of: datetime = C.AS_OF, years=C.YEARS, start_ms: int | None = None,
            end_ms: int | None = None) -> pl.DataFrame:
    """Lake last-price 5m bars read one calendar year at a time (Lake.read_asof, event_ts in [year, year + 1)), concatenated."""
    from datetime import UTC

    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    parts = []
    for y in years:
        lo, hi = datetime(y, 1, 1, tzinfo=UTC), datetime(y + 1, 1, 1, tzinfo=UTC)
        b = lk.read_asof("bars", as_of, symbols=[symbol], start=lo, end=hi, filters={"venue": venue, "price_type": "last", "freq": "5m"},
                         columns=["event_ts", "close_ts", "known_ts", "open", "high", "low", "close"])
        if b.height:
            parts.append(b)
    b = pl.concat(parts).sort("event_ts") if parts else pl.DataFrame()
    if start_ms is not None or end_ms is not None:
        t = b["event_ts"].dt.epoch("ms")
        m = pl.Series([True] * b.height)
        if start_ms is not None:
            m = m & (t >= start_ms)
        if end_ms is not None:
            m = m & (t < end_ms)
        b = b.filter(m)
    return b


def tick_frac(o_ms: np.ndarray, E: np.ndarray, table: list) -> np.ndarray:
    """Tick size / E per origin from a dated table [[start_ms, tick], ...] (sorted; the first row covers earlier dates)."""
    st = np.array([r[0] for r in table], np.int64)
    tk = np.array([r[1] for r in table], float)
    j = np.clip(np.searchsorted(st, np.asarray(o_ms, np.int64), side="right") - 1, 0, len(st) - 1)
    return tk[j] / np.asarray(E, float)


# ============================================================================ fills
def fills(H: np.ndarray, L: np.ndarray, org: dict, logE: np.ndarray, dtick: np.ndarray, k: float, hz_bars: int = C.HZ_BARS,
          limit_ticks: int = C.LIMIT_TICKS, through_ticks: int = C.THROUGH_TICKS, chunk: int = 4000) -> dict:
    """Per (origin, side): the first crossing bar of the stop (MEC-WICK-XR's detection) and the fill bar of the resting limit.
    Log-price arrays H, L; logE the origin's log close; dtick = tick / E (log units). Returns arrays over (origin, side) pairs
    that CROSS (has_fill marks the ones that fill): o, side, i (origin bar), j (crossing offset), f (fill offset, -1 if none),
    lim (log fill price)."""
    i, s, o = org["i"], org["sigma"], org["o"]
    out = {"o": [], "side": [], "i": [], "j": [], "f": [], "lim": []}
    WL, WH = swv(L, hz_bars), swv(H, hz_bars)
    for a in range(0, len(i), chunk):
        ii, ss, ee, dt = i[a:a + chunk], s[a:a + chunk], logE[a:a + chunk], dtick[a:a + chunk]
        for side in (1, -1):
            lev = ee - side * k * ss
            lim = lev - side * limit_ticks * dt
            trig = lim - side * through_ticks * dt
            W = WL[ii] if side == 1 else WH[ii]
            cross = (W <= lev[:, None]) if side == 1 else (W >= lev[:, None])
            has = cross.any(1)
            m = np.flatnonzero(has)
            hit = (W[m] <= trig[m, None]) if side == 1 else (W[m] >= trig[m, None])
            hf = hit.any(1)
            out["o"].append(o[a:a + chunk][m])
            out["side"].append(np.full(len(m), side, np.int8))
            out["i"].append(ii[m])
            out["j"].append(cross[m].argmax(1).astype(np.int16))
            out["f"].append(np.where(hf, hit.argmax(1), -1).astype(np.int16))
            out["lim"].append(lim[m])
    r = {k2: np.concatenate(v) if v else np.array([]) for k2, v in out.items()}
    r["has_fill"] = r["f"] >= 0
    return r


def pnl_bp(Cl: np.ndarray, fbar: np.ndarray, lim: np.ndarray, side: np.ndarray, h: int, maker_bp: float = C.MAKER_BP,
           taker_bp: float = C.TAKER_BP) -> np.ndarray:
    """Net P&L per fill in bp of entry notional (simple return, dollar P&L): exit at the close of bar fbar + h as taker."""
    x = np.exp(Cl[fbar + h] - lim)
    gross = np.where(side == 1, x - 1.0, 1.0 - x)
    return 1e4 * (gross - maker_bp / 1e4 - taker_bp / 1e4 * x)


def unit_day(bar: np.ndarray, g: dict) -> np.ndarray:
    return (g["t0"] + np.asarray(bar, np.int64) * g["step"]) // C.DAY


# ============================================================================ statistic
def boot_mean(y: np.ndarray, day: np.ndarray, B: int = C.B_BOOT, seed: int = C.SEED) -> np.ndarray:
    from ai_trader.research.redata import common as RC

    return RC.cluster_share_boot(np.asarray(y, float), np.asarray(day), B, seed)


def rule(mean: float, lb: float, ub: float) -> str:
    if not (np.isfinite(mean) and np.isfinite(lb) and np.isfinite(ub)):
        return "inconclusive"
    if mean > 0 and lb > 0:
        return "supports"
    if ub < 0:
        return "contradicts"
    return "inconclusive"


def era_test(y: np.ndarray, day: np.ndarray, B: int = C.B_BOOT, seed: int = C.SEED) -> dict:
    from ai_trader.research.redata import common as RC

    y = np.asarray(y, float)
    n = len(y)
    if n < 30:
        return {"n": int(n), "verdict": "inconclusive", "why": "fewer than 30 fills"}
    bt = boot_mean(y, day, B, seed)
    mu = float(y.mean())
    lb, ub = float(np.nanquantile(bt, 0.05)), float(np.nanquantile(bt, 0.95))
    se = RC.cluster_share_se(y, day)
    return {"n": int(n), "days": int(len(np.unique(day))), "mean_bp": mu, "lb90": lb, "ub90": ub, "se_cluster": se,
            "p_boot": float((1 + np.sum(bt <= 0)) / (1 + np.sum(np.isfinite(bt)))),
            "p_analytic": float(0.5 * math.erfc((mu / se) / math.sqrt(2))) if se and se > 0 else None,
            "median_bp": float(np.median(y)), "hit_rate": float((y > 0).mean()), "verdict": rule(mu, lb, ub)}


def design(g: dict, org: dict, tick_table: list, k: float = C.K, logs: tuple | None = None, through_ticks: int = C.THROUGH_TICKS) -> dict:
    """The real design: fills of both sides on the real log path (logs = (lH, lL, lC) to reuse), with era labels by origin."""
    from ai_trader.research.redata import common as RC
    from ai_trader.research.redata import wick as W

    lH, lL, lC = logs if logs is not None else (np.log(g["H"]), np.log(g["L"]), np.log(g["Cl"]))
    dt = tick_frac(org["o"], org["E"], tick_table)
    u = fills(lH, lL, org, np.log(org["E"]), dt, k, through_ticks=through_ticks)
    era = np.full(len(u["o"]), "", dtype=object)
    for e in C.SEGS:
        era[W.era_mask(u["o"], e, C.HZ_BARS * C.M5, C.EXTRA * C.M5, RC.WICK_ERAS)] = e
    u["era"] = era.astype(str)
    u["fbar"] = u["i"] + np.maximum(u["f"], 0).astype(np.int64)
    u["jbar"] = u["i"] + u["j"].astype(np.int64)
    u["day"] = unit_day(u["fbar"], g)
    return u
