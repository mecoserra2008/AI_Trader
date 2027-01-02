"""MEC-V11-RESPCURVE-L and OSA-V11-RESPML-L (IP-1 later reads; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11sig.later [as_of]

Window: target weeks (W-FRI) ending 2027-01-04 .. 2027-12-31 (forecasts at the preceding week ends). Data: V11's official 46
markets from the trendsr.forward producer's merged cache (v11hrp.later.setup_forward; yfinance revisions kept, disclosed), the
frozen fast engine (all-ones mask), common.build_panel.
MEC-V11-RESPCURVE-L: D = r_[15,20] - r_[5,10) on the window's market-weeks; lines = widest q05 / q95 recomputed on the window over
  N_W shifted-signal, common-shift, forecast-shuffle, sign-randomised and planted-linear worlds (raw and centred on each family's
  median) and the window's centred week-block (13) and market bootstraps (N_BOOT each). Supports iff D < 0 and D < lo; contradicts
  iff D > hi.
OSA-V11-RESPML-L: common.pipeline with one origin 2027-01-01 (training targets end before 2027-01-01 - 13 weeks; family chosen on
  the training window's last 3 years; refit); dMSE = MSE(best) - MSE(linear) on the window's rows; lines = widest q05 / q95 over
  N_ML whole-pipeline shifted-signal and N_ML planted-linear (common-shift) worlds on the window. Supports iff dMSE < 0 and
  dMSE < lo; contradicts iff dMSE > hi.
DATA-FAILED (inconclusive) if the merged panel ends before 2027-12-31 or fewer than 40 window weeks hold a target. Refuses before
2028-01-15. Nothing is downloaded here.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-12-31")
ORIGIN = pd.Timestamp("2027-01-01")
READ_FROM = pd.Timestamp("2028-01-15")
N_W = 1000
N_BOOT = 2000
N_ML = 40
MIN_WEEKS = 40


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"V11SIG-L: refuses before {READ_FROM.date()}")
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    P = C.build_panel(pre, M, F.signals(pre, M))
    e = P["e"]
    win = np.asarray((e >= W0) & (e <= W1)) & np.asarray(~e.isna())
    S, Z = P["S"], P["Z"]
    n_weeks = int((win & (np.isfinite(S) & np.isfinite(Z)).any(axis=1)).sum())
    if pre.dates[-1] < W1 or n_weeks < MIN_WEEKS:
        out = {"verdict_curve": "inconclusive", "verdict_ml": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date()),
               "n_weeks": n_weeks}
        C.save("later.json", out)
        return out
    rng = np.random.default_rng(C.SEED + 2027)
    # ---------------------------------------------------------------- MEC-V11-RESPCURVE-L
    D = C.d_stat(S, Z, win)
    vix = C.valid_idx(S, Z)
    fam = {"shift": [], "shift_common": [], "shuffle": [], "sign": [], "plant_lin": []}
    for _ in range(N_W):
        fam["shift"].append(C.d_stat(C.shift_world(S, vix, rng), Z, win))
        fam["shift_common"].append(C.d_stat(C.shift_common(S, rng), Z, win))
        fam["shuffle"].append(C.d_stat(C.shuffle_world(S, vix, rng), Z, win))
        fam["sign"].append(C.d_stat(S, C.sign_world(Z, rng), win))
        Sp = C.shift_common(S, rng)
        fam["plant_lin"].append(C.d_stat(Sp, Z + C.g_plant(Sp, "linear", C.B0), win))
    sets = {}
    for k, v in fam.items():
        v = np.array(v)
        sets[f"{k}_raw"] = v
        sets[f"{k}_cen"] = v - np.nanmedian(v)
    sets["weekboot"] = C.boot_weeks(S, Z, win, N_BOOT, rng)
    sets["mktboot"] = C.boot_markets(S, Z, win, N_BOOT, rng)
    lo = min(C.q(v, 0.05) for v in sets.values())
    hi = max(C.q(v, 0.95) for v in sets.values())
    v_curve = "supports" if (D < 0 and D < lo) else ("contradicts" if D > hi else "inconclusive")
    r, n = C.resp_bins(S, Z, win)
    # ---------------------------------------------------------------- OSA-V11-RESPML-L
    n_cls = len(set(P["cls"]))

    def one(Sx, Zx, SPx, XSx, VPx, seed):
        df = C.long_rows(P, S=Sx, Z=Zx, SP=SPx, XSN=XSx, VP=VPx)
        w = df["w"].to_numpy()
        df["cell"] = np.where(win[w], "HO", "")
        tm = (df["cell"] == "HO").to_numpy()
        res = C.pipeline(df, n_cls, seed=seed, origs=[("2027", ORIGIN, tm)])
        return res["dmse"]["HO"], res["choice"]

    dm, choice = one(S, Z, P["SP"], P["XSN"], P["VP"], 0)
    okf = np.isfinite(P["XSN"]) & np.isfinite(P["SP"]).all(axis=2)
    vix2 = C.valid_idx(np.where(okf, S, np.nan), Z)
    mf = {"shift": [], "plant_lin": []}
    for i in range(N_ML):
        Ss, (a, b, c) = C.shift_world(S, vix2, rng, extra=[P["SP"], P["XSN"], P["VP"]])
        mf["shift"].append(one(Ss, Z, a, b, c, i + 1)[0])
        Sc, (a, b, c) = C.shift_common(S, rng, extra=[P["SP"], P["XSN"], P["VP"]])
        mf["plant_lin"].append(one(Sc, Z + C.g_plant(Sc, "linear", C.B0), a, b, c, i + 1)[0])
    mlo = min(C.q(v, 0.05) for v in mf.values())
    mhi = max(C.q(v, 0.95) for v in mf.values())
    v_ml = "supports" if (dm < 0 and dm < mlo) else ("contradicts" if dm > mhi else "inconclusive")
    out = {"verdict_curve": v_curve, "D": D, "lo": lo, "hi": hi, "r": r, "n": n,
           "per_set": {k: {"q05": C.q(v, 0.05), "q95": C.q(v, 0.95)} for k, v in sets.items()},
           "verdict_ml": v_ml, "dmse": dm, "ml_lo": mlo, "ml_hi": mhi, "ml_choice": choice,
           "n_weeks": n_weeks, "panel_end": str(pre.dates[-1].date()), "as_of": str(as_of.date())}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
