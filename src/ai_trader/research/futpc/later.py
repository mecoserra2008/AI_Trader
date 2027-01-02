"""FUTPC IP-1 later reads (frozen at the premise commit): MEC-FUT-PCTSM-L and DIR-FUT-PCTREND-L.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpc.later [as_of]

Data: V11's official 46 markets from the trendsr.forward producer's merged cache (trendhs.panel.inputs('forward') via
v11hrp.later.setup_forward; yfinance revisions kept, disclosed); futhz.common.weekly_panel on all 46 names; the PC schedule of
futpc.common on the merged panel (point in time). Window: calendar 2027 (weekly rows whose target week ends in [2027-01-04,
2027-12-31]; daily sessions in the same span for the book). Refuses before 2028-01-15. DATA-FAILED (inconclusive) if the merged panel
ends before 2027-12-24 or the window holds fewer than 40 weeks. Nothing is downloaded here.

  * MEC-FUT-PCTSM-L: D = PC-average - market-average 52-week sign-regressor slope on the window (markets with >= 20 paired weeks);
    lines = widest q05 / q95 over 200 own-series shift worlds, 200 sign-flip worlds (13-week blocks), 200 random-rotation (Haar) and
    200 variance-weighted frame families (raw) and the window's week-block bootstrap (1,000, centred); supports iff D > hi;
    contradicts iff D < lo.
  * DIR-FUT-PCTREND-L: the factor-trend book's net daily Sharpe on the window's sessions vs 100 random-rotation and 100
    variance-weighted frame books (raw) and the window's centred stationary bootstrap (mean block 20 sessions, 2,000); supports iff
    S > 0 and S > hi; contradicts iff S < lo.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH

from . import common as C

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-12-31")
NEED_END = pd.Timestamp("2027-12-24")
READ_FROM = pd.Timestamp("2028-01-15")
MIN_WEEKS = 40


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"FUTPC-L: refuses before {READ_FROM.date()}")
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    P = FH.weekly_panel(pre, names=list(pre.names))
    Z = P["Z"]
    T = FH.target(Z)
    td = FH.target_dates(P["dates"])
    rows = np.asarray((td >= W0) & (td <= W1))
    if pre.dates[-1] < NEED_END or rows.sum() < MIN_WEEKS:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    rng = np.random.default_rng(C.SEED + 2027)
    W = Z.shape[0]
    out = {"as_of": str(as_of.date()), "panel_end": str(pre.dates[-1].date()), "weeks": int(rows.sum())}
    sched = C.pc_schedule(Z, P["dates"])
    Xp, Yp, _ = C.factor_xy(Z, T, sched)
    Xm, Ym = C.market_xy(Z)
    cr = {"HO": rows}
    n = (np.isfinite(Xm) & np.isfinite(Ym) & rows[:, None]).sum(0)
    inc = {"HO": n >= C.MIN_N_HO}
    r = C.d_stat(Xp, Yp, Xm, Ym, rows, "HO")
    D, ma = r["D"], r["mkt_avg"]
    fams = {"shift": C.shift_family(Xp, Yp, Xm, Ym, cr, rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200), inc)["HO"],
            "flip": C.flip_family(Xp, Yp, Xm, Ym, cr, C.sign_signs(W, 200, rng), inc)["HO"],
            "rot": C.family_frames(Z, T, sched, C.haar_frames, 200, rng, cr)["HO"] - ma,
            "spec": C.family_frames(Z, T, sched, C.spec_frames, 200, rng, cr)["HO"] - ma,
            "wboot": C.week_boot(Xp, Yp, Xm, Ym, rows, inc["HO"], 1000, rng)}
    lo, hi, _ = C.lines_from(fams, {"wboot"})
    out["MEC-FUT-PCTSM-L"] = {"verdict": "supports" if D > hi else ("contradicts" if D < lo else "inconclusive"), "D": D,
                              "pc_avg": r["pc_avg"], "mkt_avg": ma, "lo": lo, "hi": hi}
    # DIR-FUT-PCTREND-L
    A = C.daily_arrays(pre, names=list(pre.names))
    Dm = C.ewmac_markets(A["zd"])
    sel = np.asarray((A["dates"] >= W0) & (A["dates"] <= W1))
    net = C.book_returns(A, C.book_positions(A, Dm, sched, P["ends"]))["net"][0]
    S = C.sharpe_d(net[sel])
    fam_b = {}
    for nm, fn in (("rot", C.haar_frames), ("spec", C.spec_frames)):
        v = []
        for _ in range(5):
            fr = fn(sched, Z.shape[1], 20, rng)
            nets = C.book_returns(A, C.book_positions(A, Dm, sched, P["ends"], fr))["net"]
            v += [C.sharpe_d(x[sel]) for x in nets]
        fam_b[nm] = np.asarray(v)
    fam_b["boot"] = C.boot_sharpe_centred(net[sel], 2000, rng)
    lo, hi, _ = C.lines_from(fam_b, {"boot"})
    out["DIR-FUT-PCTREND-L"] = {"verdict": "supports" if (S > 0 and S > hi) else ("contradicts" if S < lo else "inconclusive"),
                                "sharpe": S, "lo": lo, "hi": hi}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
