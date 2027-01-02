"""TRCROWD later reads (frozen at the premise commit): MEC-FUT-TSCROWD-L and FWD-COTR5S-F, both on calendar 2027, read on or after
2028-01-15. Nothing is downloaded here.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trcrowd.later [tscrowd|cotr5s] [as_of]

Data: prices from the trendsr.forward producer's merged cache (v11hrp.later.setup_forward: V11's official 46, fastv11 all-ones mask;
yfinance revisions kept, disclosed); COT z from data/research/cotx/panel.parquet as it stands at the read (cotrisk.v11.cot_z_table /
usable_z: release strictly before the session, stale > 112 days = missing). No passive CFTC producer exists (D-COTR5S-FEED): both
reads are DATA-FAILED (inconclusive) unless the user refreshes the COTX panel (cotx_data fetch, then build) through 2027-12.

  * MEC-FUT-TSCROWD-L: the parent's crowding gap in its interaction form (premise finding: the split form's crowded slope is
    undefined in a one-year window, since almost no market has crowded rows of both signs): D_int = d in y = a_i + b x + d x crowd
    (market FE on all usable rows; x = sign(26-week z-sum), y = next week's z, crowded = |z156| >= 1.5 on the trend's side) on rows
    whose target week ends 2027-01-04 .. 2027-12-31; lines = widest q025 / q975 (premise fix 2) over 200 shifted-z, 200 random-flag,
    200 planted (centred) worlds and 1,000 week-block and 1,000 market-block bootstrap draws (centred); supports iff D_int < lo;
    contradicts iff D_int > hi; the split-form D reported. DATA-FAILED if the COT panel's last release is before 2027-12-17, the price panel ends before
    2027-12-24 or the window holds fewer than 20 crowded rows.
  * FWD-COTR5S-F: H-COTR-5s's cap (SIGNAL x 0.5 where the usable session z has |z| >= 1.5 with SIGNAL's sign; the slim path that
    reproduced the stored capped sleeve to 2e-17) vs V11 on sessions 2027-01-04 .. 2027-12-31; weekly (W-FRI, compounded) CVaR5 as a
    positive loss (volmon.sizing.es); D = CVaR5(capped) - CVaR5(V11); the daily Sharpe difference reported. Lines = widest q05 / q95
    over 100 random-flag caps (each market's real window flag column circularly shifted by an independent offset in [20, n - 20]
    sessions inside the window; raw) and 2,000 draws of the paired weekly stationary bootstrap (mean block 4 weeks; centred).
    Supports iff D < lo; contradicts iff D > hi. DATA-FAILED as above or if the window holds fewer than 200 sessions.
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
NEED_REL = pd.Timestamp("2027-12-17")
READ_FROM = pd.Timestamp("2028-01-15")


def _guard_date(as_of) -> pd.Timestamp:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"TRCROWD-L: refuses before {READ_FROM.date()}")
    return as_of


def _last_release(ztab: dict) -> pd.Timestamp:
    return max(pd.Timestamp(g["release"].max()) for g in ztab.values() if len(g))


def read_tscrowd(as_of: str | None = None) -> dict:
    as_of = _guard_date(as_of)
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    ztab = C.cot_ztab()
    last_rel = _last_release(ztab)
    Pc = C.panel(pre, ztab)
    X, Y, Zc, td = Pc["X"], Pc["Y"], Pc["Z"], Pc["tdates"]
    use = C.usable_rows(Zc, X, Y)
    crowd = C.crowd_flags(Zc, X, C.THR)
    rows = np.asarray((pd.DatetimeIndex(td) >= W0) & (pd.DatetimeIndex(td) <= W1))
    n_c = int((use & crowd & rows[:, None]).sum())
    base = {"as_of": str(as_of.date()), "panel_end": str(pre.dates[-1].date()), "cot_last_release": str(last_rel.date()), "crowded_rows": n_c}
    if pre.dates[-1] < NEED_PX or last_rel < NEED_REL or n_c < 20:
        out = base | {"verdict": "inconclusive", "data_failed": True}
        C.save("later_tscrowd.json", out)
        return out
    rng = np.random.default_rng(C.SEED + 2027)
    Xc, Xu = C.split(X, use, crowd)
    D_split, bc, bu = C.d_stat(Xc, Xu, Y, rows)          # reported only: undefined when no market has crowded rows of both signs
    D = C.d_int(X, Y, use, crowd, rows)
    rate = crowd.sum(0) / np.maximum(use.sum(0), 1)
    nl = len(td) - C.live_start(Y)
    sh, rd, pl = [], [], []
    for _ in range(200):
        Zs = C.shift_z(Zc, rng)
        sh.append(C.d_int(X, Y, C.usable_rows(Zs, X, Y), C.crowd_flags(Zs, X, C.THR), rows))
        rd.append(C.d_int(X, Y, use, C.random_flags(use, rate, rng), rows))
    for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, 200):
        Yp = C.planted_Y(Y, X, crowd, int(s), 0.0)
        pl.append(C.d_int(X, Yp, C.usable_rows(Zc, X, Yp), crowd, rows))
    fams = {"shift": sh, "random": rd, "planted": pl, "wboot": C.week_boot_dint(X, Y, use, crowd, rows, 1000, rng),
            "mboot": C.market_boot_dint(X, Y, use, crowd, rows, 1000, rng)}
    lo, hi, _ = C.lines_rule(fams, {"planted", "wboot", "mboot"}, q_lo=0.025)
    out = base | {"D_int": D, "D_split": D_split, "b_c": bc, "b_u": bu, "lo": lo, "hi": hi, "verdict": C.rule_ho(D, (lo, hi)),
                  "data_failed": False}
    C.save("later_tscrowd.json", out)
    return out


def read_cotr5s(as_of: str | None = None) -> dict:
    as_of = _guard_date(as_of)
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    ztab = C.cot_ztab()
    last_rel = _last_release(ztab)
    win = np.asarray((pre.dates >= W0) & (pre.dates <= W1))
    base = {"as_of": str(as_of.date()), "panel_end": str(pre.dates[-1].date()), "cot_last_release": str(last_rel.date()),
            "window_sessions": int(win.sum())}
    if pre.dates[-1] < NEED_PX or last_rel < NEED_REL or win.sum() < 200:
        out = base | {"verdict": "inconclusive", "data_failed": True}
        C.save("later_cotr5s.json", out)
        return out
    SIG = F.signals(pre, M)
    Z = C.usable_z(ztab, list(pre.names), pre.dates)
    SIGc, flag = C.cap_signal(SIG, Z)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    cap = F.simulate(pre, M, SIGNAL=SIGc)["net"]

    def wk(s):
        return C.weekly(s[(s.index >= W0) & (s.index <= W1)])

    j = pd.concat({"c": wk(cap), "v": wk(off)}, axis=1).dropna()
    a, b = j["c"].to_numpy(), j["v"].to_numpy()
    D = C.es5(a) - C.es5(b)
    jd = pd.concat({"c": cap, "v": off}, axis=1).dropna()
    jd = jd[(jd.index >= W0) & (jd.index <= W1)]
    dSR = C.sharpe_d(jd["c"]) - C.sharpe_d(jd["v"])
    rng = np.random.default_rng(C.SEED + 2028)
    ix = np.flatnonzero(win)
    n = len(ix)
    rand = []
    for _ in range(100):
        rf = flag.copy()
        for k in range(flag.shape[1]):
            rf[ix, k] = np.roll(flag[ix, k], int(rng.integers(20, n - 20)))
        s = np.where(rf & np.isfinite(SIG), SIG * C.CAP_SCALE, SIG)
        rr = F.simulate(pre, M, SIGNAL=s)["net"]
        jr = pd.concat({"c": wk(rr), "v": wk(off)}, axis=1).dropna()
        rand.append(C.es5(jr["c"].to_numpy()) - C.es5(jr["v"].to_numpy()))
    bt = C.pair_week_boot(a, b, 2000, rng)
    lo, hi, _ = C.lines_from({"randcap": rand, "boot": bt}, {"boot"})
    out = base | {"D": D, "dSR": dSR, "lo": lo, "hi": hi, "weeks": int(len(j)), "flag_share_window": float(flag[win].sum() / max(np.isfinite(SIG[win]).sum(), 1)),
                  "verdict": "supports" if D < lo else ("contradicts" if D > hi else "inconclusive"), "data_failed": False}
    C.save("later_cotr5s.json", out)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "tscrowd"
    at = sys.argv[2] if len(sys.argv) > 2 else None
    print({"tscrowd": read_tscrowd, "cotr5s": read_cotr5s}[which](at))
