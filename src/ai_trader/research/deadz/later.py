"""DEADZ forward read (frozen at the premise commit): OVL-V11-DEADZ-F on calendar 2027, read on or after 2028-01-15. Nothing is
downloaded here.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deadz.later [as_of]

Data: prices from the trendsr.forward producer's merged cache (v11hrp.later.setup_forward: V11's official 46, fastv11 all-ones
mask; yfinance revisions kept, disclosed), which the desk loop trendsr_fwd extends daily (passive).

OVL-V11-DEADZ-F: fastv11.simulate with the daily SIGNAL set to 0 where |SIGNAL| < 5 on sessions 2027-01-04 .. 2027-12-31 (buffer,
  tau, IDM and vol gate unchanged; SIGNAL untouched before the window) vs V11 on the same engine; D = weekly (W-FRI, compounded)
  net Sharpe of the flattened book minus V11's on the window's common weeks (common.overlay_window). Lines = widest q025 / q975
  over 100 risk-matched random-flatten engine runs (each market's real window dead-zone column, restricted to its finite-SIGNAL
  sessions, circularly shifted by an independent offset in [20, n - 20]; the shifted cells scaled by 1 - rho_k so that the
  removed |SIGNAL| mass equals the real dead zone's per market; raw) and 2,000 paired weekly stationary bootstrap draws (mean
  block 4 weeks; centred) (premise fixes: risk matching and q975). Supports iff D > hi; contradicts iff D < lo; inconclusive
  otherwise. Reported: the plain random-flatten arm (the same shifted cells set to 0; its own lines), the daily Sharpe
  difference, the flattened share, turnover (traded risk per unit of mean gross risk) and the traded / gross risk ratios.
  DATA-FAILED (inconclusive) if the panel ends before 2027-12-24, the window holds fewer than 200 sessions, or fewer than 40 of the
  46 markets have at least 200 own bars in the window. Refuses before 2028-01-15.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-12-31")
NEED_PX = pd.Timestamp("2027-12-24")
READ_FROM = pd.Timestamp("2028-01-15")
MIN_SESS = 200
MIN_MKTS = 40
N_RF = 100
N_BOOT = 2000


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"DEADZ-F: refuses before {READ_FROM.date()}")
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    win = np.asarray((pre.dates >= W0) & (pre.dates <= W1))
    own = np.array([int(((pre.dates[r] >= W0) & (pre.dates[r] <= W1)).sum()) for r in pre.rows])
    base = {"as_of": str(as_of.date()), "panel_end": str(pre.dates[-1].date()), "window_sessions": int(win.sum()),
            "markets_with_200_bars": int((own >= MIN_SESS).sum()), "n_markets": len(pre.names)}
    if pre.dates[-1] < NEED_PX or win.sum() < MIN_SESS or (own >= MIN_SESS).sum() < MIN_MKTS:
        out = base | {"verdict": "inconclusive", "data_failed": True}
        C.save("later.json", out)
        return out
    SIG = F.signals(pre, M)
    rng = np.random.default_rng(C.SEED + 2027)
    r = C.overlay_window(pre, M, SIG, W0, W1, N_RF, N_BOOT, rng)
    out = base | r | {"data_failed": False}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
