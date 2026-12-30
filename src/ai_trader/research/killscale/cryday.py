"""D-KILL-CRYDAY: does a calendar-time, vol-scaled daily unit (as K1 FUT) make the crypto kill rules era-stable?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name killscale --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.cryday run

Unit. Per WS16 sleeve (KILLMON's trades closed by FORWARD_START with its daily marks): the real-calendar marked sum M(D) at UTC day
ends (closed trades at net R, open trades at their daily mark, as killmon.cohort.seq_path on the real calendar), the daily marked
P&L P(D) = M(D) - M(D - 1) in R, and the unit y(D) = P(D) / sd(P over D - 90 .. D - 1) (trailing 90 days, lagged; from the 91st
day; days up to 2026-06-30). Standardised as killfut.fut.standardise.
Sharpe grid. A per-trade edge m maps to the unit's annualised Sharpe S(m) = m x mean_D[a(D) / sd_{D-1}] / sd(y) x sqrt(365), a(D) =
sum over the trades open at D of 1 / hold_days (the edge accrues pro rata, as killmon.cohort.Draw); working S(+0.10), zero, losing
S(-0.30), from the whole IS sample (the per-era mapping is reported).
Rules: killfut.fut.calibrate / evaluate (CUSUM, SPRT, group-sequential with yearly looks; rolling 365-day mean < 0 daily and
every 30 days), thresholds at P(kill within 3 years | working) = 0.10 on an independent calibration set (10,000 paths), evaluation
20,000 x 5 years for the primary; era shapes 2020-05 .. 2023-06 (A) and 2023-07 .. 2026-06 (B): thresholds from the full sample,
from A and from B, read on every shape (10,000 paths each). Arm 'edge mapping': each era read at its own S(+0.10) / S(-0.30) with
the thresholds calibrated on the other era's S grid (a +0.10 R sleeve in era B judged with era A's calendar thresholds).
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C
from . import seqs as Q

PPY = 365.0
T_YEARS, CAL_YEARS = 5, 3
VOL_WIN = 90
B_EVAL, B_ERA = 20_000, 10_000
END = "2026-06-30"
ERA_SPLIT = {"A": ("2020-01-01", "2023-06-30"), "B": ("2023-07-01", "2026-06-30")}


def daily_unit(sleeve: str) -> pd.DataFrame:
    trades, offs, vals = Q.sleeve_inputs(sleeve)
    ent = np.array([t["entry_ms"] for t in trades], np.int64)
    ext = np.array([t["exit_ms"] for t in trades], np.int64)
    r = np.array([t["R"] for t in trades])
    d0 = int(ent.min() // C.DAY_MS)
    d_end = int(pd.Timestamp(END).value // 10**6 // C.DAY_MS) + 1            # day end index of 2026-06-30 24:00
    nd = d_end - d0                                                         # day ends d0 + 1 .. d_end
    M = np.zeros(nd + 1)
    A = np.zeros(nd + 1)
    closed_add = np.zeros(nd + 2)
    for i in range(len(r)):
        e_d = int(ent[i] // C.DAY_MS) + 1
        x_d = int(-(-ext[i] // C.DAY_MS))
        if e_d > d_end:
            continue
        if x_d <= d_end:
            closed_add[x_d - d0] += r[i]
        a, b = e_d, min(x_d - 1, d_end)
        if b >= a:
            dd = np.arange(a, b + 1)
            j = dd - ent[i] // C.DAY_MS
            o0 = offs[i]
            ln = offs[i + 1] - o0
            j = np.clip(j, 0, ln - 1)
            M[a - d0:b - d0 + 1] += vals[o0 + j]
            hold_days = max((ext[i] - ent[i]) / C.DAY_MS, 1.0 / 24)
            A[a - d0:b - d0 + 1] += 1.0 / hold_days
    M += np.cumsum(closed_add)[: nd + 1]
    days = pd.to_datetime((np.arange(d0, d_end + 1) - 1) * C.DAY_MS, unit="ms")   # label = the UTC date whose end it is
    df = pd.DataFrame({"M": M, "a": A}, index=days).iloc[1:]
    df["P"] = df["M"].diff()
    df = df.iloc[1:]
    sd = df["P"].rolling(VOL_WIN, min_periods=VOL_WIN).std(ddof=1).shift(1)
    df["sd_prev"] = sd
    df["y"] = df["P"] / sd
    return df.dropna()


def s_map(df: pd.DataFrame, m: float) -> float:
    y = df["y"].to_numpy()
    acc = (df["a"] / df["sd_prev"]).to_numpy()
    return float(m * acc.mean() / np.std(y, ddof=1) * math.sqrt(PPY))


def run() -> dict:
    from ai_trader.research.killfut import fut as KF
    from ai_trader.research.killmon import cohort as KC

    out = {"id": "D-KILL-CRYDAY", "sleeves": {}}
    T, t_cal = int(T_YEARS * PPY), int(CAL_YEARS * PPY)
    looks = [int(k * PPY) for k in range(1, T_YEARS + 1)]
    horizons = {"1y": int(PPY), "3y": t_cal, "5y": T}
    for si, sleeve in enumerate(KC.SLEEVES):
        t00 = time.time()
        df = daily_unit(sleeve)
        z, mu, sd = KF.standardise(df["y"].to_numpy())
        Sg = {"work": s_map(df, 0.10), "zero": 0.0, "lose": s_map(df, -0.30)}
        eras = {e: df.loc[a:b] for e, (a, b) in ERA_SPLIT.items()}
        zs = {"full": z}
        sg_era = {}
        for e, de in eras.items():
            zs[e] = KF.standardise(de["y"].to_numpy())[0]
            sg_era[e] = {"work": s_map(de, 0.10), "lose": s_map(de, -0.30)}
        res = {"unit": {"days": len(df), "first": str(df.index[0].date()), "last": str(df.index[-1].date()), "y_sd": sd, "hist_sharpe": mu / sd * math.sqrt(PPY),
                        "era_days": {e: len(de) for e, de in eras.items()}, "acf1_y": float(pd.Series(z).autocorr(1))},
               "S_grid_full": Sg, "S_grid_by_era": sg_era}
        seed0 = C.SEED + 4000 + 100_000 * si
        cals = {nm: KF.calibrate(zz, PPY, Sg["work"], Sg["lose"], t_cal, looks, seed0 + 10 + k) for k, (nm, zz) in enumerate(zs.items())}
        res["calibration"] = {nm: {k: v for k, v in c.items() if k in ("h", "c", "b", "k", "m0", "m1")} for nm, c in cals.items()}
        C.log(f"[cryday] {sleeve} S grid {Sg}; thresholds {res['calibration']}")
        cells = {}
        for ri, (rd, zz) in enumerate(zs.items()):
            for ci, (cal_nm, cal) in enumerate(cals.items()):
                n = B_EVAL if (rd == "full" and cal_nm == "full") else B_ERA
                cells[f"{cal_nm}->{rd}"] = KF.run_block(f"cryday {sleeve} {cal_nm}->{rd}", zz, 0.01, PPY, Sg, T, cal, looks, 365, 30, {}, None, horizons,
                                                        seed0 + 1000 * (3 * ri + ci) + 500, n)
                C.save("D-KILL-CRYDAY.json", {**out, "partial": {sleeve: {**res, "cells": cells}}})
        # arm: per-trade edge mapping (each era at its own S(+0.10) / S(-0.30), thresholds calibrated on the other era's grid)
        arm = {}
        for k, (rd, other) in enumerate((("A", "B"), ("B", "A"), ("A", "A"), ("B", "B"))):
            cal_o = KF.calibrate(zs[other], PPY, sg_era[other]["work"], sg_era[other]["lose"], t_cal, looks, seed0 + 60 + k)
            g = {"work_own": sg_era[rd]["work"], "zero": 0.0, "lose_own": sg_era[rd]["lose"]}
            arm[f"{other}->{rd}"] = {"cal": {kk: cal_o[kk] for kk in ("h", "c", "b", "k")},
                                     "oc": KF.run_block(f"cryday {sleeve} edge {other}->{rd}", zs[rd], 0.01, PPY, g, T, cal_o, looks, 365, 30, {}, None, horizons,
                                                        seed0 + 70_000 + 1000 * k, B_ERA)}
        res["cells"] = cells
        res["arm_edge_mapping"] = arm
        res["elapsed_s"] = time.time() - t00
        out["sleeves"][sleeve] = res
        C.save("D-KILL-CRYDAY.json", out)
    out["result"] = "descriptive"
    C.save("D-KILL-CRYDAY.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
