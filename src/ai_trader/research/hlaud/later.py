"""AUD-BIAS-HALFLIFE-L (IP-1 later read; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.hlaud.later [as_of]

Panel 2 forward: V11's frozen engine on the official 46 markets from the trendsr.forward producer's merged cache
(v11hrp.later.setup_forward; all-ones mask), the per-market weekly sleeve and live flags rebuilt from it
(robtime.common.official_weekly). Month-end origins 2027-01-31 .. 2027-09-30 (90-day targets ending by 2027-12-29); forecasts,
entry (3 years of live history), k_h walk-forward (12 completed origins; every completed pair since 2008, purged) and losses
exactly as in common.design / walk_k / errors. dL = L_180 - L_inf, G = L_60 - L_180 on the window's pairs. Lines: the widest
centred q025 / q975 (zero-centred, premise fix 6; the F1 worlds' mean is reported as the noise margin), over F1 (100 no-information worlds of the same panel, demeaned 9-week block shuffles), F2 (circular block
bootstrap of the window's origins, 3-origin blocks, 2,000) and F3 (pair swap, 3-origin blocks, 2,000). Supports iff dL > hi and
G > 0; contradicts iff dL < lo. DATA-FAILED (inconclusive) if the panel ends before 2027-12-24 or fewer than 7 window origins
are scored. Refuses before 2028-01-15. Nothing is downloaded (passive cache; yfinance revisions kept, disclosed).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import common as C

O0, O1 = pd.Timestamp("2027-01-31"), pd.Timestamp("2027-09-30")
READ_FROM = pd.Timestamp("2028-01-15")
N_W = 100
N_B = 2000


def stat_of(P: C.Panel, X: np.ndarray):
    Q = C.world_panel(P, X)
    D = C.design(Q, last_month=O1)
    K, _ = C.walk_k(D["F"], D["Y"], D["E"], D["od"], D["tend"])
    seg = (D["od"] >= O0) & (D["od"] <= O1) & np.isfinite(K).all(0)
    return C.seg_stats(C.errors(D, K), seg)


def read(as_of: str | None = None) -> dict:
    from ai_trader.research.robtime import common as RC
    from ai_trader.research.v11hrp import later as LT
    from ai_trader.research.v11u import fastv11 as F

    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"HLAUD-L: refuses before {READ_FROM.date()}")
    pre, M = LT.setup_forward()
    SIG = F.signals(pre, M)
    _, Wk, Lv = RC.official_weekly(pre, M, SIG)
    P = C.sleeve_panel(Wk, Lv[Wk.columns].to_numpy(bool), label="v11sleeve_fwd")
    if P.rend[-1] < pd.Timestamp("2027-12-24") + pd.Timedelta(days=6):
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(P.rend[-1].date())}
        C.save("later.json", out)
        return out
    s = stat_of(P, P.X)
    if s["n_orig"] < 7:
        out = {"verdict": "inconclusive", "data_failed": True, "n_orig": s["n_orig"]}
        C.save("later.json", out)
        return out
    rng = np.random.default_rng(C.SEED + 2028)
    f1 = np.array([stat_of(P, C.noinfo_world(P, rng, True))["dL"] for _ in range(N_W)])
    c0 = float(f1.mean())                          # the no-information noise margin (reported; lines stay zero-centred: fix 6)
    f1 = f1 - c0
    f2 = C.boot_F2(s["sd_o"], s["n_o"], N_B, rng, block=3)
    f3 = C.swap_F3(s["sd_o"], s["n_o"], N_B, rng, block=3)
    lo = min(C.q(f1, 0.025), C.q(f2, 0.025), C.q(f3, 0.025))
    hi = max(C.q(f1, 0.975), C.q(f2, 0.975), C.q(f3, 0.975))
    out = {"dL": s["dL"], "G": s["G"], "L": dict(zip(C.HNAMES, s["L"].tolist())), "n_pairs": s["n_pairs"], "n_orig": s["n_orig"],
           "noise_margin": c0, "lo": lo, "hi": hi, "verdict": C.verdict(s["dL"], s["G"], lo, hi), "dm_t_diagnostic": C.dm_t(s["sd_o"], s["n_o"]),
           "panel_end": str(P.rend[-1].date())}
    C.save("later.json", out)
    C.log("[later]", out)
    return out


if __name__ == "__main__":
    read(sys.argv[1] if len(sys.argv) > 1 else None)
