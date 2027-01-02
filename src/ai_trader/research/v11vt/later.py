"""AUD-V11-VOLCAL-L (IP-1 later read; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11vt.later [as_of]

The parent's statistic on the 2027 H1 window [2027-01-04, 2027-06-30]: VR5 of V11's net daily book return (the frozen fast engine
on the official 46 markets from the trendsr.forward producer's merged cache, v11hrp.later.setup_forward; all-ones mask). Lines
recomputed on the window: widest q05 / q95 over N_W lag-destroyed worlds (the five non-North-American markets each circularly
shifted >= 252 own rows, book rebuilt), N_A AAFT book surrogates (per-market, independent phases) and the window's stationary
block bootstrap (mean block 20 sessions) centred on VR 1, and N_A planted-a worlds (the two sleeves with the window's contemporaneous covariance, t(5), the
book's vol path, no serial dependence). Supports iff VR5 > 1 and VR5 > hi; contradicts iff VR5 < lo.
DATA-FAILED (inconclusive) if the merged panel ends before 2027-06-30 or the window holds fewer than 100 sessions.
Refuses before 2027-07-15. Nothing is downloaded here (passive cache; yfinance revisions kept, disclosed).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-06-30")
READ_FROM = pd.Timestamp("2027-07-15")
N_W = 100
N_A = 500
MIN_DAYS = 100


def window(x: pd.Series) -> pd.Series:
    return x[(x.index >= W0) & (x.index <= W1)]


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"V11VT-L: refuses before {READ_FROM.date()}")
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    if pre.dates[-1] < W1 or int(((pre.dates >= W0) & (pre.dates <= W1)).sum()) < MIN_DAYS:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    SIG = F.signals(pre, M)
    o = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    x = window(o["net"])
    vr = C.vr_series(x)
    rng = np.random.default_rng(C.SEED + 2027)
    ks = [pre.names.index(n) for n in C.NONNA]
    lag = []
    for _ in range(N_W):
        p = C.rotate_pre(pre, C.draw_lags(pre, ks, rng))
        lag.append(C.vr_series(window(F.simulate(p, M, SIGNAL=F.signals(p, M))["net"])))
    inst = o["inst"]
    Xa = C.aaft_book(inst, N_A, rng)
    m = np.asarray((inst.index >= W0) & (inst.index <= W1))
    aa = C.vr_mat(Xa[:, m], C.week_starts(inst.index[m]))
    bt = C.boot_vr_centred(x, C.N_BOOT, rng)
    # planted-a worlds (the premise's fourth family): the two sleeves with the window's contemporaneous covariance, t(5), the
    # book's EWM vol path, no serial dependence
    nn = [c for c in inst.columns if c in C.NONNA]
    na = [c for c in inst.columns if c not in C.NONNA]
    Z = np.column_stack([inst[nn].sum(axis=1).to_numpy(), inst[na].sum(axis=1).to_numpy()])[m]
    Lc = np.linalg.cholesky(np.cov(Z.T))
    book = o["net"]
    sc = book.ewm(span=64, min_periods=20).std().shift(1).bfill().reindex(inst.index).to_numpy()[m]
    sc = sc / np.nanmean(sc)
    st = C.week_starts(inst.index[m])
    pa = np.array([C.vr_mat(((rng.standard_t(5, size=(int(m.sum()), 2)) / np.sqrt(5 / 3)) @ Lc.T * sc[:, None]).sum(axis=1)[None, :], st)[0]
                   for _ in range(N_A)])
    fams = {"lag": np.array(lag), "aaft": aa, "planted_a": pa, "boot": bt}
    lo = min(C.q(v, 0.05) for v in fams.values())
    hi = max(C.q(v, 0.95) for v in fams.values())
    verdict = "supports" if (vr > 1 and vr > hi) else ("contradicts" if vr < lo else "inconclusive")
    out = {"verdict": verdict, "VR5": vr, "lo": lo, "hi": hi, "per_family": {k: {"q05": C.q(v, 0.05), "q95": C.q(v, 0.95)} for k, v in fams.items()},
           "n_days": int(len(x)), "panel_end": str(pre.dates[-1].date()), "as_of": str(as_of.date())}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
