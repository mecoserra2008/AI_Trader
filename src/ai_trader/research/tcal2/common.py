"""TCAL2 common definitions (registration research/hypotheses_pending/TCAL2.yaml)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tcal2"
MODEL_DIR = ROOT / "data" / "models" / "tcal_v2"
MODEL_PATH = MODEL_DIR / "cost_model_v2.json"
TQ = ROOT / "data" / "research" / "tardis_deribit" / "quotes"
REC = ROOT / "data" / "research" / "deribit_rec"
TOOL_VERSION = "tcal_v2.0"
COINS = ("BTC", "ETH")
MIN_TWO = 30                  # two-sided minute snapshots per instrument-hour
MAX_REL_HALF = 0.5            # (ask - bid) / mid <= 1
CELL_DTE = (5.0, 9.0)
CELL_DELTA = (0.40, 0.60)
CRIT_CELL = 0.20
CRIT_ALL = 0.35
PANEL_HOURS = (0, 4, 8, 12, 16, 20)
VAL_DAYS = ("2026-12-25", "2026-12-26", "2026-12-27", "2026-12-28")
TEN_B = ((0.0, 2.0, "t<=2d"), (2.0, 10.0, "t3-10d"), (10.0, 45.0, "t11-45d"), (45.0, 1e9, "t>45d"))
DEL_B = ((0.40, 0.61, "d40-60"), (0.25, 0.40, "d25-40"), (0.10, 0.25, "d10-25"), (0.0, 0.10, "d<10"), (0.61, 1.01, "itm>61"))


def b76_absdelta(F, K, sig, T, call):
    v = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    a = ndtr(d1)
    return np.abs(np.where(call, a, a - 1.0))


def tick_floor_rel(mid_coin):
    """optw2.cost.half_vec's floor (half a tick) as a share of mid; mid in coin units."""
    mid_coin = np.asarray(mid_coin, dtype=float)
    tick = np.where(mid_coin >= 0.005, 0.0005, 0.0001)
    return 0.5 * tick / mid_coin


def tcal_design(K, S, dte, iv):
    """TCAL v1's 4-column design (tcal.analyse.calib): [1, min(|ln K/S|, 0.5), ln clip dte, ln clip iv]."""
    K, S, dte, iv = (np.asarray(x, dtype=float) for x in (K, S, dte, iv))
    return np.column_stack([np.ones(len(K)), np.minimum(np.abs(np.log(K / S)), 0.5), np.log(np.clip(dte, 0.25, 120)),
                            np.log(np.clip(iv, 0.1, 3.0))])


def bucket(x, bounds, lo_closed: bool) -> list:
    out = []
    for v in np.asarray(x, dtype=float):
        nm = None
        for lo, hi, n in bounds:
            if (lo <= v < hi) if lo_closed else (lo < v <= hi):
                nm = n
                break
        out.append(nm)
    return out


def in_cell(dte, absdelta):
    dte, absdelta = np.asarray(dte, dtype=float), np.asarray(absdelta, dtype=float)
    return (dte >= CELL_DTE[0]) & (dte <= CELL_DTE[1]) & (absdelta >= CELL_DELTA[0]) & (absdelta <= CELL_DELTA[1])


def med_abs(e) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.median(np.abs(e))) if len(e) else math.nan


def med(e) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.median(e)) if len(e) else math.nan
