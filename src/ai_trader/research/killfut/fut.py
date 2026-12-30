"""D-KILL-FUT and D-KILL-BOOK: operating characteristics of declared kill rules on the V11 futures sleeve and on the v1c' book.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name killfut --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.fut fut     # -> D-KILL-FUT.json
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.fut book    # -> D-KILL-BOOK.json

Paths: stationary bootstrap (v1ch.odds.path_idx, mean block 20 days) of the standardised history, shifted so the annualised
Sharpe equals S (sd 1 units: y = z[idx] + S / sqrt(ppy)). Returns for drawdown rules: r = y x the history's daily sd in
return units. Rules (first kill day within the horizon):
  K1      as coded (FUT): mean of the first 100 active days of the unit (V[FUT] / TGT) < -0.30 (one look at day 100);
          arm: the same check repeated on every later block of 100 days.
  K2      as coded (book): compounded max DD (v1ch maxdd_rows convention) > 18.11 % (FcP) / 15.17 % (Fc).
  ROLL    rolling Sharpe < 0 (FUT 252 active days, book 365 days), checked every day from the first full window; arm
          checked every 21 / 30 days.
  DD2B    compounded max DD since the start > 2 x the block-bootstrap p95 of 182-calendar-day max DD (D-DDP95 method B:
          1,000 x 182, block 20, ideation14 seed) on the trailing 3 years before 2026-07-01 of the same stream.
  CUSUM   Page: C_t = max(0, C_{t-1} + k - y_t), k = (mu0 + mu1) / 2, kill at C_t > h.
  SPRT    S_t = sum (y_t - k) (Gaussian log-LR up to scale), kill at S_t <= -c (kill boundary only).
  GS      group-sequential: looks at year ends (FUT, 5) or half-years (book, 4); Z_k = (mean_k - mu0) / (sd_k / sqrt(n_k)),
          kill iff Z_k < -b sqrt(K / k) (O'Brien-Fleming shape).
  h, c and b are set on an independent calibration set (separate seed, 10,000 paths) so that P(kill within the calibration
  horizon | S0) = 0.10 (FUT: 3 years at 0.47; book: 2 years at 0.896). Reported per (rule, S): P(kill within 1 / 3 / 5
  years) (book: 181 days / 1 / 2 years), the median time to a kill among killed paths.
"""

from __future__ import annotations

import gc
import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C

B_EVAL = 20_000
B_CAL = 10_000
CHUNK = 2_500
BLOCK = 20.0
ALPHA = 0.10
SEED_EVAL, SEED_CAL = C.SEED + 100, C.SEED + 200


# ------------------------------------------------------------------------------------------------ path helpers
def path_idx(n_base: int, length: int, reps: int, block: float, seed: int) -> np.ndarray:
    from ai_trader.research.v1ch import odds as OD

    return OD.path_idx(n_base, length, reps, block=block, seed=seed)


def maxdd_running(r: np.ndarray) -> np.ndarray:
    """Running max DD magnitude (paths x T) of compounded r, peaks from the first day's equity (maxdd_rows convention)."""
    eq = np.cumprod(1.0 + r, axis=1)
    dd = 1.0 - eq / np.maximum.accumulate(eq, axis=1)
    return np.maximum.accumulate(dd, axis=1)


def first_idx(mask: np.ndarray) -> np.ndarray:
    """1-based day of the first True per row, 0 if none."""
    anyh = mask.any(axis=1)
    return np.where(anyh, mask.argmax(axis=1) + 1, 0)


def cusum_stats(y: np.ndarray, k: float, h: float | None, t_cal: int) -> tuple[np.ndarray, np.ndarray]:
    """(max of C_t over the first t_cal days, first day with C_t > h or 0)."""
    n, T = y.shape
    c = np.zeros(n)
    mx = np.zeros(n)
    first = np.zeros(n, np.int64)
    for t in range(T):
        c = np.maximum(0.0, c + k - y[:, t])
        if t < t_cal:
            mx = np.maximum(mx, c)
        if h is not None:
            new = (first == 0) & (c > h)
            first[new] = t + 1
    return mx, first


def sprt_stats(y: np.ndarray, k: float, c: float | None, t_cal: int) -> tuple[np.ndarray, np.ndarray]:
    S = np.cumsum(y - k, axis=1)
    mx = (-S[:, :t_cal]).max(axis=1)
    first = first_idx(S <= -c) if c is not None else np.zeros(len(y), np.int64)
    return mx, first


def gs_z(y: np.ndarray, looks: list[int], m0: float) -> np.ndarray:
    Z = np.full((len(y), len(looks)), np.inf)
    cs, cs2 = np.cumsum(y, axis=1), np.cumsum(y * y, axis=1)
    for j, n in enumerate(looks):
        if n > y.shape[1]:
            continue
        m = cs[:, n - 1] / n
        v = (cs2[:, n - 1] - n * m * m) / (n - 1)
        Z[:, j] = (m - m0) / np.sqrt(np.maximum(v, 1e-300) / n)
    return Z


def gs_b(Z: np.ndarray, kcal: int, alpha: float = ALPHA) -> float:
    K = Z.shape[1]
    w = np.sqrt(K / np.arange(1, K + 1))[:kcal]

    def p(b):
        return float(np.mean(np.any(Z[:, :kcal] < -b * w, axis=1)))

    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if p(mid) > alpha else (lo, mid)
    return hi


def gs_first(Z: np.ndarray, b: float, looks: list[int]) -> np.ndarray:
    K = Z.shape[1]
    w = np.sqrt(K / np.arange(1, K + 1))
    hit = Z < -b * w
    anyh = hit.any(axis=1)
    return np.where(anyh, np.asarray(looks)[hit.argmax(axis=1)], 0)


def roll_first(y: np.ndarray, W: int, every: int = 1) -> np.ndarray:
    """First day t >= W (checked every `every` days from W) with the trailing W-day mean < 0."""
    cs = np.concatenate([np.zeros((len(y), 1)), np.cumsum(y, axis=1)], axis=1)
    T = y.shape[1]
    days = np.arange(W, T + 1, every)
    roll = cs[:, days] - cs[:, days - W]
    hit = roll < 0
    anyh = hit.any(axis=1)
    return np.where(anyh, days[hit.argmax(axis=1)], 0)


def boot_p95(r_cal: np.ndarray, seed: int = 20261230) -> float:
    """D-DDP95 method B on a trailing calendar-day window (1,000 x 182, block 20, ideation14 SEED)."""
    from ai_trader.research.ideation14 import book as IB

    idxB = path_idx(len(r_cal), 182, 1000, 20.0, seed)
    return float(np.quantile(IB._wdd(np.nan_to_num(r_cal)[idxB]), 0.95))


# ------------------------------------------------------------------------------------------------ engine
def calibrate(z: np.ndarray, ppy: float, s0: float, s1: float, t_cal: int, looks: list[int], seed: int, n_paths: int = B_CAL) -> dict:
    """h, c (90th percentile of the calibration-horizon maxima at S0) and b (bisection) on an independent path set."""
    m0, m1 = s0 / math.sqrt(ppy), s1 / math.sqrt(ppy)
    k = 0.5 * (m0 + m1)
    kcal = sum(1 for n in looks if n <= t_cal)
    mxc, mxs, Zs = [], [], []
    for j, st in enumerate(range(0, n_paths, CHUNK)):
        nb = min(CHUNK, n_paths - st)
        idx = path_idx(len(z), t_cal, nb, BLOCK, seed + j)
        y = z[idx] + m0
        mxc.append(cusum_stats(y, k, None, t_cal)[0])
        mxs.append(sprt_stats(y, k, None, t_cal)[0])
        Zs.append(gs_z(y, [n for n in looks if n <= t_cal], m0))
        del idx, y
    Z = np.concatenate(Zs)
    Zfull = np.full((len(Z), len(looks)), np.inf)
    Zfull[:, :Z.shape[1]] = Z
    return {"k": k, "m0": m0, "m1": m1, "h": float(np.quantile(np.concatenate(mxc), 1 - ALPHA)), "c": float(np.quantile(np.concatenate(mxs), 1 - ALPHA)),
            "b": gs_b(Zfull, kcal), "t_cal": t_cal, "n_paths": n_paths, "seed": seed}


def evaluate(z: np.ndarray, sd_ret: float, ppy: float, S: float, T: int, cal: dict, looks: list[int], roll_w: int, roll_every: int,
             dd_thr: dict, k1: dict | None, seed: int, n_paths: int = B_EVAL) -> dict[str, np.ndarray]:
    """First kill day (0 = none within T) per rule over n_paths paths at Sharpe S."""
    m = S / math.sqrt(ppy)
    out: dict[str, list] = {}

    def add(key, v):
        out.setdefault(key, []).append(v)

    for j, st in enumerate(range(0, n_paths, CHUNK)):
        nb = min(CHUNK, n_paths - st)
        idx = path_idx(len(z), T, nb, BLOCK, seed + j)
        y = z[idx] + m
        del idx
        if k1 is not None:
            n, thr = k1["n"], k1["thr_y"]
            mm = y[:, :n].mean(axis=1)
            add("K1_as_coded", np.where(mm < thr, n, 0))
            blocks = y[:, : (T // n) * n].reshape(nb, T // n, n).mean(axis=2) < thr
            add("K1_repeated_100", np.where(blocks.any(axis=1), (blocks.argmax(axis=1) + 1) * n, 0))
        add("ROLL_daily", roll_first(y, roll_w, 1))
        add(f"ROLL_every{roll_every}", roll_first(y, roll_w, roll_every))
        r = y * sd_ret
        dd = maxdd_running(r)
        for nm, thr in dd_thr.items():
            add(nm, first_idx(dd > thr))
        del r, dd
        add("CUSUM", cusum_stats(y, cal["k"], cal["h"], 1)[1])
        add("SPRT", sprt_stats(y, cal["k"], cal["c"], 1)[1])
        add("GS", gs_first(gs_z(y, looks, cal["m0"]), cal["b"], looks))
        del y
        gc.collect()
    return {k: np.concatenate(v) for k, v in out.items()}


def oc(first: np.ndarray, horizons: dict[str, int], ppy: float) -> dict:
    killed = first > 0
    res = {f"P_kill_within_{lab}": float(np.mean(killed & (first <= d))) for lab, d in horizons.items()}
    res["median_years_to_kill"] = float(np.median(first[killed]) / ppy) if killed.any() else None
    res["P_kill_ever_in_horizon"] = float(killed.mean())
    return res


def run_block(name: str, z: np.ndarray, sd_ret: float, ppy: float, S_grid: dict, T: int, cal: dict, looks: list[int], roll_w: int, roll_every: int,
              dd_thr: dict, k1: dict | None, horizons: dict, seed: int, n_paths: int = B_EVAL) -> dict:
    res = {}
    for j, (lab, S) in enumerate(S_grid.items()):
        t0 = time.time()
        f = evaluate(z, sd_ret, ppy, S, T, cal, looks, roll_w, roll_every, dd_thr, k1, seed + 1000 * j, n_paths)
        res[lab] = {"S": S, "rules": {k: oc(v, horizons, ppy) for k, v in f.items()}}
        C.log(f"[{name}] {lab} S={S:+.3f}: " + ", ".join(f"{k} {v[list(horizons)[-1] and 'P_kill_within_' + list(horizons)[-1]]:.3f}" for k, v in res[lab]["rules"].items())
              + f" ({time.time() - t0:.0f}s)")
    return res


def standardise(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    return (x - mu) / sd, mu, sd


# ------------------------------------------------------------------------------------------------ D-KILL-FUT
FUT_S = {"+0.57": 0.57, "+0.47": 0.47, "+0.20": 0.20, "+0.00": 0.0, "-0.30": -0.30}
FUT_T_YEARS, FUT_CAL_YEARS = 5, 3


def fut_inputs() -> dict:
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SP

    _W, V, _meta = BT.load_v()
    f_all = V[SP.FUT]
    f = f_all.loc[:"2026-06-30"]
    u = (f[(f != 0) & f.notna()] / SP.TGT).astype(float)
    cal = f_all.loc["2023-07-01":"2026-06-30"].fillna(0.0).to_numpy(float)
    full = f_all.loc[:"2026-06-30"].dropna()
    full = full.loc[full.index >= u.index[0]].fillna(0.0).to_numpy(float)
    del _W, V
    return {"u": u, "trail3y_cal": cal, "full_cal": full, "TGT": SP.TGT}


def class_inputs() -> dict:
    d = pd.read_parquet(C.R / "trendsr" / "daily_futures.parquet")
    out = {}
    for c in [c for c in d.columns if c.startswith("V0_cls_")]:
        x = d[c].loc[:"2026-06-30"]
        act = x[(x != 0) & x.notna()].astype(float)
        cal = x.loc["2023-07-01":"2026-06-30"].fillna(0.0).to_numpy(float)
        out[c] = {"x": act, "trail3y_cal": cal}
    return out


def d_kill_fut() -> dict:
    from ai_trader.research.killmon import k1oc as K1

    t00 = time.time()
    # RB-1: K1 FUT's table (D-K1-OC) rebuilt exactly with KILLMON's code
    ref = C.load_json(C.R / "killmon" / "D-K1-OC.json")["K1_FUT"]
    mine = K1.k1_fut()
    rb = {s: {"mine": mine["by_S"][s]["P_K1_fires"], "ref": ref["by_S"][s]["P_K1_fires"]} for s in ref["by_S"]}
    rb_ok = all(v["mine"] == v["ref"] for v in rb.values()) and abs(mine["unit_sd"] - ref["unit_sd"]) < 1e-12
    C.log(f"[fut] RB-1 K1 FUT: {rb_ok} {rb}")
    if not rb_ok:
        raise SystemExit("RB-1 failed: D-K1-OC's K1 FUT table not reproduced")
    I = fut_inputs()
    u = I["u"].to_numpy()
    years = (I["u"].index[-1] - I["u"].index[0]).days / 365.25
    ppy = len(u) / years
    z, mu_u, sd_u = standardise(u)
    sd_ret = sd_u * I["TGT"]
    T, t_cal = int(round(FUT_T_YEARS * ppy)), int(round(FUT_CAL_YEARS * ppy))
    looks = [int(round(k * ppy)) for k in range(1, FUT_T_YEARS + 1)]
    horizons = {"1y": int(round(ppy)), "3y": t_cal, "5y": T}
    p95_3y = boot_p95(I["trail3y_cal"])
    p95_full = boot_p95(I["full_cal"])
    dd_thr = {"DD2B_trail3y": 2 * p95_3y, "DD2B_full": 2 * p95_full}
    k1 = {"n": 100, "thr_y": (-0.30 - 0.0) / sd_u}            # u-mean < -0.30  <=>  y-mean < -0.30 / sd_u (y = u / sd_u, mean shifted separately)
    out = {"id": "D-KILL-FUT", "rb1_K1_FUT": {"ok": rb_ok, "cells": rb}, "unit": {"active_days": len(u), "first": str(I["u"].index[0].date()),
           "last": str(I["u"].index[-1].date()), "active_days_per_year": ppy, "unit_sd": sd_u, "hist_sharpe": mu_u / sd_u * math.sqrt(ppy)},
           "dd_p95_boot_trail3y": p95_3y, "dd_p95_boot_full": p95_full, "dd_thresholds": dd_thr, "horizons_days": horizons, "looks": looks}
    # K1 in y units: y = (u - mu_u)/sd_u + m; u = y*sd_u (the shift m replaces the mean) -> u-mean < -0.30 <=> y-mean < -0.30/sd_u
    cal = calibrate(z, ppy, 0.47, -0.30, t_cal, looks, SEED_CAL)
    out["calibration"] = cal
    C.log(f"[fut] calibration {cal}")
    out["primary"] = run_block("fut", z, sd_ret, ppy, FUT_S, T, cal, looks, 252, 21, dd_thr, k1, horizons, SEED_EVAL)
    C.save("D-KILL-FUT.json", out)
    # arm: eras (shape from 2005-2015 or 2016-2026H1 days; thresholds from the primary calibration, plus each era's own)
    out["eras"] = {}
    for era, (lo, hi) in {"2005-2015": ("2005-01-01", "2015-12-31"), "2016-2026H1": ("2016-01-01", "2026-06-30")}.items():
        ue = I["u"].loc[lo:hi].to_numpy()
        ze, _, sde = standardise(ue)
        cal_e = calibrate(ze, ppy, 0.47, -0.30, t_cal, looks, SEED_CAL + 7)
        res_e = run_block(f"fut {era}", ze, sde * I["TGT"], ppy, {"+0.47": 0.47, "+0.00": 0.0, "-0.30": -0.30}, T, cal, looks, 252, 21, dd_thr,
                          {"n": 100, "thr_y": -0.30 / sde}, horizons, SEED_EVAL + 50_000, B_EVAL // 2)
        out["eras"][era] = {"active_days": len(ue), "unit_sd": sde, "calibration_own_era": {k: cal_e[k] for k in ("h", "c", "b")}, "oc_primary_thresholds": res_e}
        C.save("D-KILL-FUT.json", out)
    # arm: the 7 V0 class sleeves (sd-1 units; thresholds recalibrated on each class's shape; K1 at the FUT unit's -0.30 / 1.25 sd)
    out["classes"] = {}
    for cname, ci in class_inputs().items():
        x = ci["x"].to_numpy()
        yrs = (ci["x"].index[-1] - ci["x"].index[0]).days / 365.25
        ppy_c = len(x) / yrs
        zc, mu_c, sd_c = standardise(x)
        Tc, tc = int(round(FUT_T_YEARS * ppy_c)), int(round(FUT_CAL_YEARS * ppy_c))
        looks_c = [int(round(k * ppy_c)) for k in range(1, FUT_T_YEARS + 1)]
        cal_c = calibrate(zc, ppy_c, 0.47, -0.30, tc, looks_c, SEED_CAL + 11, B_CAL // 2)
        scale = sd_ret / 1.0                                   # returns scaled to the FUT unit's daily vol
        thr_c = {"DD2B_trail3y": 2 * boot_p95(ci["trail3y_cal"] / sd_c * sd_ret)}
        res_c = run_block(f"class {cname}", zc, scale, ppy_c, {"+0.47": 0.47, "+0.00": 0.0, "-0.30": -0.30}, Tc, cal_c, looks_c, int(round(ppy_c)), 21,
                          thr_c, {"n": 100, "thr_y": -0.30 / sd_u}, {"1y": int(round(ppy_c)), "3y": tc, "5y": Tc}, SEED_EVAL + 90_000, B_EVAL // 4)
        out["classes"][cname] = {"active_days": len(x), "first": str(ci["x"].index[0].date()), "ppy": ppy_c, "hist_sharpe": mu_c / sd_c * math.sqrt(ppy_c),
                                 "calibration": {k: cal_c[k] for k in ("h", "c", "b")}, "dd_thr": thr_c, "oc": res_c}
        C.save("D-KILL-FUT.json", out)
    out["result"] = "descriptive"
    out["elapsed_s"] = time.time() - t00
    C.save("D-KILL-FUT.json", out)
    return out


# ------------------------------------------------------------------------------------------------ D-KILL-BOOK
BOOK_S = {"S_d3": None, "p10": None, "zero": 0.0, "-0.30": -0.30}
BOOK_T, BOOK_CAL = 730, 730


def book_bases() -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.v11u import common as UC
    from ai_trader.research.v1ch import common as V

    a = pd.read_parquet(UC.OUT / "books.parquet")["LIQ6-H|PIT-LIQ50"]
    a_is = V.seg(a, V.IS0, V.CUT - pd.Timedelta(days=1))
    a_tr = V.seg(a, pd.Timestamp("2023-07-01"), V.CUT - pd.Timedelta(days=1))
    o = VC.books("v1bP")["v1c"]
    o_is = o.loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    o_tr = o.loc["2023-07-01":V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    c = VC.books("v1b")["v1c"]
    c_is = c.loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    c_tr = c.loc["2023-07-01":V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    return {"LIQ6H_PITLIQ50_analog": (np.asarray(a_is, float), np.asarray(a_tr, float)), "v1cP_official": (o_is, o_tr), "v1c_official": (c_is, c_tr)}


def d_kill_book() -> dict:
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import odds as OD

    t00 = time.time()
    deb = C.load_json(C.R / "ideation13" / "D-V1C-DEBIAS3.json")
    S_d3, (p10, p90) = deb["S_d3"], deb["S_d3_interval80"]
    S_grid = {"S_d3": S_d3, "p10": p10, "zero": 0.0, "-0.30": -0.30}
    bases = book_bases()
    # RB-1: D-K1-OC's K2 cells on the analog shape (k1oc.k2's path_idx / simulate / maxdd_rows, 181 days)
    ref = C.load_json(C.R / "killmon" / "D-K1-OC.json")["K2"]["bases"]["LIQ6H_PITLIQ50_analog_shape"]["days"]["181"]
    x = bases["LIQ6H_PITLIQ50_analog"][0]
    sd_d = float(np.std(x, ddof=1))
    zz = (x - x.mean()) / sd_d
    idx = OD.path_idx(len(zz), 181, OD.N_PATHS)
    rb = {}
    for lab, S in (("S_d3", S_d3), ("zero", 0.0)):
        dd = V.maxdd_rows(OD.simulate(zz, sd_d, idx, S))
        rb[lab] = {"P_FcP_mine": float(np.mean(dd > 2.0 * 0.0905693566)), "P_FcP_ref": ref[lab]["P_K2_FcP_18.11"], "q95_mine": float(np.quantile(dd, 0.95)),
                   "q95_ref": ref[lab]["maxdd_q95"]}
    del idx
    rb_ok = all(v["P_FcP_mine"] == v["P_FcP_ref"] and abs(v["q95_mine"] - v["q95_ref"]) < 1e-12 for v in rb.values())
    C.log(f"[book] RB-1 K2: {rb_ok} {rb}")
    if not rb_ok:
        raise SystemExit("RB-1 failed: D-K1-OC's K2 cells not reproduced")
    out = {"id": "D-KILL-BOOK", "rb1_K2": {"ok": rb_ok, "cells": rb}, "S_grid": S_grid, "S_d3_p90": p90, "bases": {}}
    ppy = 365.0
    horizons = {"181d": 181, "1y": 365, "2y": 730}
    looks = [182, 365, 547, 730]
    for bi, (bn, (x_is, x_tr)) in enumerate(bases.items()):
        z, _, sd = standardise(x_is)
        p95 = boot_p95(x_tr)
        dd_thr = {"K2_FcP_18.11": 2.0 * 0.0905693566, "K2_Fc_15.17": V.THR_C, "DD2B_trail3y": 2 * p95}
        b_out = {"days": len(x_is), "vol_ann": sd * math.sqrt(ppy), "hist_sharpe": float(np.mean(x_is) / sd * math.sqrt(ppy)), "dd_p95_boot_trail3y": p95,
                 "dd_thresholds": dd_thr, "alternatives": {}}
        alts = {"H1_zero": 0.0, "H1_-0.30": -0.30} if bi == 0 else {"H1_zero": 0.0}
        for an, s1 in alts.items():
            cal = calibrate(z, ppy, S_d3, s1, BOOK_CAL, looks, SEED_CAL + 300 + bi)
            res = run_block(f"book {bn} {an}", z, sd, ppy, S_grid, BOOK_T, cal, looks, 365, 30, dd_thr, None, horizons, SEED_EVAL + 300_000 + 10_000 * bi,
                            B_EVAL if bi == 0 else B_EVAL // 2)
            b_out["alternatives"][an] = {"calibration": cal, "oc": res}
            C.save("D-KILL-BOOK.json", {**out, "bases": {**out["bases"], bn: b_out}})
        # ROLL arm with a 182-day window (fires inside the FcP read)
        out["bases"][bn] = b_out
        C.save("D-KILL-BOOK.json", out)
    out["result"] = "descriptive"
    out["elapsed_s"] = time.time() - t00
    C.save("D-KILL-BOOK.json", out)
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        t0 = time.time()
        r = {"fut": d_kill_fut, "book": d_kill_book}[a]()
        C.log(a, "done", f"{time.time() - t0:.0f}s")
