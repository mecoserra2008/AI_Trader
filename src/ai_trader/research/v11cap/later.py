"""OVL-V11-EQCAP-L (IP-1 later read; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11cap.later [as_of]

The parent's construction on the 2027 H1 window [2027-01-04, 2027-06-30]: V11's frozen engine on the official 46 markets from the
trendsr.forward producer's merged cache (v11hrp.later.setup_forward; all-ones mask), the equity class's budget capped at 0.15 with
the excess pro rata, the IDM on held weekly correlation pairs, tau re-fitted so that P1 2010-18's realised vol equals V11's on the
same panel; D = net Sharpe(capped) - net Sharpe(V11) on the window's days. Lines recomputed on the window: widest q05 / q95 over
N_W RCAP and N_W RCLUS worlds (raw and centred; each its own budgets, weekly IDM and tau re-fit) and the centred stationary
bootstrap of the real paired weeks (both skews). Supports iff D > 0 and D > hi; contradicts iff D < lo.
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
MIN_DAYS = 100


def window_d(a: pd.Series, b: pd.Series) -> float:
    from ai_trader.research.v11hrp import common as H

    j = H.pair_frame(a, b)
    x = j[(j.index >= W0) & (j.index <= W1)]
    return H.sharpe(x.a) - H.sharpe(x.b)


def read(as_of: str | None = None) -> dict:
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11hrp import later as LT

    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"V11CAP-L: refuses before {READ_FROM.date()}")
    pre, M = LT.setup_forward()
    if pre.dates[-1] < W1 or int(((pre.dates >= W0) & (pre.dates <= W1)).sum()) < MIN_DAYS:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    SIG = F.signals(pre, M)
    uni = C.universe(pre, M, SIG)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    target = C.p1_vol(off)
    wp = C.weekly_pairs(pre, uni)
    mem = C.eq_members(pre)
    s, m, _, _ = C.capped_stream(pre, M, SIG, uni, mem, C.CAP, wp, target)
    D = window_d(s, off)
    rng = np.random.default_rng(C.SEED + 2027)
    K = len(pre.names)
    pool = C.placebo_pool(pre, uni)
    Rp = C.pre_is_corr(pre, pool)
    size = int(mem.sum())
    fam = {"rcap": [], "rclus": []}
    for _ in range(N_W):
        for k in fam:
            mk = C.draw_rcap(pool, size, K, rng) if k == "rcap" else C.draw_rclus(pool, Rp, size, K, rng)
            sw, _, _, _ = C.capped_stream(pre, M, SIG, uni, mk, C.CAP, wp, target)
            fam[k].append(window_d(sw, off))
    j = H.pair_frame(s, off)
    x = j[(j.index >= W0) & (j.index <= W1)]
    Mw, _ = H.week_moments(x)
    db = H.boot_d(Mw, H.sb_weeks(len(Mw), C.N_BOOT, C.BOOT_BLOCK_W, rng)) - D
    fams = {"boot+": db, "boot-": -db}
    for k, v in fam.items():
        v = np.array(v)
        fams[f"{k}_raw"] = v
        fams[f"{k}_c"] = v - np.median(v)
    ln = H.lines_of(fams)
    verdict = "supports" if (D > 0 and D > ln["hi"]) else ("contradicts" if D < ln["lo"] else "inconclusive")
    out = {"verdict": verdict, "D": D, "lines": ln, "tau_mult": m, "n_days": int(len(x)), "panel_end": str(pre.dates[-1].date()),
           "as_of": str(as_of.date())}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
