"""OVL-V11-HRP-L (IP-1 later read; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11hrp.later [as_of]

The parent's construction on the 2027 H1 window [2027-01-04, 2027-06-30]: V11's frozen engine on the official 46 markets, HRP
budgets (single linkage, trailing-252 W-FRI week-sum correlations, monthly origins) vs 1/n; D = net Sharpe(HRP) - net Sharpe(V11)
on the window's days. Lines recomputed on the window: widest q05 / q95 over N_W PERM and N_W RTREE worlds (raw and centred) and the
centred stationary bootstrap of the real paired weeks (both skews). Supports iff D > 0 and D > hi; contradicts iff D < lo.
Data: the trendsr.forward producer's merged cache (data/research/trendsr/forward/raw, refreshed by its daily cycle; passive, nothing is
downloaded here) through at least 2027-06-30, else DATA-FAILED (inconclusive); yfinance revisions kept (disclosed). Refuses before 2027-07-15.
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
MIN_DAYS = 100


def window_d(a: pd.Series, b: pd.Series) -> float:
    j = C.pair_frame(a, b)
    x = j[(j.index >= W0) & (j.index <= W1)]
    return C.sharpe(x.a) - C.sharpe(x.b)


def setup_forward():
    """V11's official 46 markets from the trendsr.forward producer's merged cache (trendhs.panel.inputs('forward'): forward raw
    first, TRENDSR's frozen cache otherwise), the fast engine, all-ones mask (46 markets, no YM)."""
    from ai_trader.research.trendhs import panel as TP

    fr, meta, fx, rf = TP.inputs("forward")
    pre = F.precompute(fr, meta, fx, rf)
    return pre, np.ones((len(pre.dates), len(pre.names)), np.int32)


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"V11HRP-L: refuses before {READ_FROM.date()}")
    pre, M = setup_forward()
    if pre.dates[-1] < W1 or int(((pre.dates >= W0) & (pre.dates <= W1)).sum()) < MIN_DAYS:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    SIG = F.signals(pre, M)
    uni = C.universe(pre, M, SIG)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    mats = C.origin_mats(pre, uni, C.CORR_KIND)
    hrp = [(t, cols, C.w_hrp(R)) for t, cols, R in mats]
    s = C.simulate_w(pre, M, SIG, W=C.daily_weights(pre, uni, hrp))
    D = window_d(s, off)
    rng = np.random.default_rng(C.SEED + 2027)
    fam = {"perm": [], "rtree": []}
    for name in fam:
        for _ in range(N_W):
            vecs = ([(t, cols, w[rng.permutation(len(w))]) for t, cols, w in hrp] if name == "perm"
                    else [(t, cols, C.bisect(R, rng.permutation(len(cols)))) for t, cols, R in mats])
            fam[name].append(window_d(C.simulate_w(pre, M, SIG, W=C.daily_weights(pre, uni, vecs)), off))
    j = C.pair_frame(s, off)
    x = j[(j.index >= W0) & (j.index <= W1)]
    Mw, _ = C.week_moments(x)
    db = C.boot_d(Mw, C.sb_weeks(len(Mw), C.N_BOOT, C.BOOT_BLOCK_W, rng)) - D
    fams = {"boot+": db, "boot-": -db}
    for k, v in fam.items():
        v = np.array(v)
        fams[f"{k}_raw"] = v
        fams[f"{k}_c"] = v - np.median(v)
    ln = C.lines_of(fams)
    verdict = "supports" if (D > 0 and D > ln["hi"]) else ("contradicts" if D < ln["lo"] else "inconclusive")
    out = {"verdict": verdict, "D": D, "lines": ln, "n_days": int(len(x)), "panel_end": str(pre.dates[-1].date()), "as_of": str(as_of.date())}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
