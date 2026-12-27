"""OPTW3 O4 skew (block OPTW3, family OPTW3-O4): vega-neutral 25-delta risk reversals, delta-hedged, held to expiry, traded
when the 30 d (7 d) RR25 is extreme vs its own 52-week history (z_rr) AND vs realised skew (z_e, residual of RR25 on the
trailing 720 h realised skewness over the previous 104 Fridays).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name optw3_o4 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.optw3.skew BTC|ETH
      -> data/research/optw3/o4_<coin>_{tr,dl,sig}.parquet
Every Friday: tenor {35, 7} x direction {+1 long RR, -1 short RR} x hedge {BAND10 MCHASE, D24 TAKER} simulated (8 sims), so
every variant, the always-on payment and the sign placebo read the same simulations.
"""

from __future__ import annotations

import math
import sys
import time
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import books as B
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import sim as SM

TENORS = {35: (35, 28, 49), 7: (7, 5, 9)}
HEDGES = (("BAND10", "MCHASE"), ("D24", "TAKER"))
SIG_FIRST = {"BTC": date(2020, 1, 3), "ETH": date(2024, 11, 22)}


def realised_skew(ctx: CM.Ctx3, t: int, hours: int = 720) -> float:
    j1 = int(np.searchsorted(ctx.ms, t))
    j0 = j1 - hours
    if j0 < 1 or j1 >= len(ctx.ms) or ctx.ms[j1] != t or ctx.ms[j0] != t - hours * CM.H_MS:
        return float("nan")
    r = np.diff(np.log(ctx.op[j0 - 1: j1 + 1].astype(float)))
    r = r[np.isfinite(r)]
    if len(r) < 0.8 * hours:
        return float("nan")
    r = r - r.mean()
    sd = r.std()
    return float(np.mean(r ** 3) / sd ** 3) if sd > 0 else float("nan")


def signals(ctx: CM.Ctx3) -> pl.DataFrame:
    rows = []
    d = SIG_FIRST[ctx.coin]
    while d <= CM.LAST_EXPIRY:
        t0 = CM.ms_of(d, 8)
        S0 = ctx.S_at(t0)
        surf = ctx.surface_for(d, 8)
        rec = {"day": d, "rr30": float("nan"), "rr7": float("nan"), "rs": realised_skew(ctx, t0)}
        if S0 is not None and surf:
            p, _, c = B.tenor_metric(surf, S0, t0, 30.0)
            rec["rr30"] = c - p
            p, _, c = B.tenor_metric(surf, S0, t0, 7.0)
            rec["rr7"] = c - p
        rows.append(rec)
        d += timedelta(days=7)
    s = pl.DataFrame(rows)
    for col in ("rr30", "rr7"):
        x = s[col].to_numpy().astype(float)
        rs = s["rs"].to_numpy().astype(float)
        zr, ze = np.full(len(x), np.nan), np.full(len(x), np.nan)
        for i in range(len(x)):
            h = x[max(0, i - 52): i]
            h = h[np.isfinite(h)]
            if len(h) >= 26 and np.isfinite(x[i]) and h.std(ddof=1) > 0:
                zr[i] = (x[i] - h.mean()) / h.std(ddof=1)
            a, b = x[max(0, i - 104): i], rs[max(0, i - 104): i]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 52 and np.isfinite(x[i]) and np.isfinite(rs[i]):
                X = np.column_stack([np.ones(ok.sum()), b[ok]])
                beta, *_ = np.linalg.lstsq(X, a[ok], rcond=None)
                res = a[ok] - X @ beta
                sd = res.std(ddof=2)
                if sd > 0:
                    ze[i] = (x[i] - (beta[0] + beta[1] * rs[i])) / sd
        s = s.with_columns(pl.Series(f"zr_{col}", zr), pl.Series(f"ze_{col}", ze))
    return s


def stress_sizing(legs: list[dict], S0: float) -> float:
    L1 = max(B.stress_unit_loss(legs, S0), B.stress_unit_loss([{**lg, "w": -lg["w"]} for lg in legs], S0))
    return B.STRESS_BUDGET * B.CAP / L1 if np.isfinite(L1) and L1 > 0 else float("nan")


def rr_legs(ctx: CM.Ctx3, d: date, T: int, direction: int) -> list[dict] | None:
    t0 = CM.ms_of(d, 8)
    S0 = ctx.S_at(t0)
    surf = ctx.surface_for(d, 8)
    if S0 is None or not surf:
        return None
    tgt, lo, hi = TENORS[T]
    e = B.pick_expiry(surf, t0, tgt, lo, hi)
    if e is None or e > CM.LAST_EXPIRY:
        return None
    sr = surf[e]
    kc = B.strike_delta(ctx, sr, d, e, S0, t0, 0.25, "C")
    kp = B.strike_delta(ctx, sr, d, e, S0, t0, -0.25, "P")
    sc = CM.leg_state(sr, S0, kc, t0, e, "C")
    sp = CM.leg_state(sr, S0, kp, t0, e, "P")
    if not (sc["vega"] > 0 and sp["vega"] > 0):
        return None
    wp = -sc["vega"] / sp["vega"]
    return [{"cp": "C", "K": kc, "e": e, "w": float(direction)}, {"cp": "P", "K": kp, "e": e, "w": float(direction) * wp}]


def build(coin: str) -> None:
    t_start = time.time()
    ctx = CM.Ctx3(coin)
    ticks, marks = CM.Ticks(coin), CM.Marks(coin, hours=(7,))
    sig = signals(ctx)
    CM.save(sig.with_columns(pl.lit(coin).alias("coin")), f"o4_{coin}_sig.parquet")
    st = SM.Store()
    for d in CM.fridays(coin):
        for T in TENORS:
            for dr in (1, -1):
                for hs, ex in HEDGES:
                    legs = rr_legs(ctx, d, T, dr)
                    if legs is None:
                        continue
                    try:
                        r = CM.tranche(ctx, ticks, marks, legs, d, 8, stress_sizing, hedge=hs, exe=ex)
                    except (ValueError, ZeroDivisionError, KeyError, IndexError) as e:
                        print(f"skip {coin} {d} T{T} {dr} {hs}: {type(e).__name__} {e}", flush=True)
                        r = None
                    st.add(r, coin=coin, T=T, dir=dr, hedge=f"{hs}_{ex}")
        if d.day <= 7 and d.month == 1:
            print(f"{coin} {d} sims {st.sid} {time.time() - t_start:.0f}s", flush=True)
    tr, dl = st.frames()
    CM.save(tr, f"o4_{coin}_tr.parquet")
    CM.save(dl, f"o4_{coin}_dl.parquet")
    print(f"{coin} O4 done: {st.sid} sims, {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
    _ = math
