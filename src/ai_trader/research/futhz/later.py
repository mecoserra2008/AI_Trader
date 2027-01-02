"""FUTHZ IP-1 later reads (frozen at the premise commit): MEC-FUT-TSMTERM-L, DIR-FUT-WKREV-L, OVL-V11-SPEEDTILT-L.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futhz.later [as_of]

Data: V11's official 46 markets from the trendsr.forward producer's merged cache (trendhs.panel.inputs('forward') via
v11hrp.later.setup_forward; yfinance revisions kept, disclosed); the frozen fast engine with an all-ones mask. Window: calendar 2027
(weekly rows whose target week ends in [2027-01-04, 2027-12-31]; daily sessions in the same span for the tilt). Lines recomputed on
the window with the parents' families. Refuses before 2028-01-15. DATA-FAILED (inconclusive) if the merged panel ends before
2027-12-24 or the window holds fewer than 40 weeks. Nothing is downloaded here.

  * MEC-FUT-TSMTERM-L: the parent's four lag coefficients (sign regressors, market FE) on the window; lines = widest q05 / q95 over 200
    own-series shift worlds, 200 sign-flip worlds (13-week blocks), 200 planted 12-month worlds (centred) and the window's week-block
    (1,000) and market-block (1,000) bootstraps (centred); supports iff b26 > hi, b52 > hi, b1 < lo and b4 < lo; contradicts iff b1 > hi
    and b4 > hi.
  * DIR-FUT-WKREV-L: the reversal book's net weekly Sharpe on the window vs 200 shifted-signal and 200 sign-flip worlds and the window's
    centred week-block bootstrap (2,000); supports iff S > 0 and S > hi; contradicts iff S < lo.
  * OVL-V11-SPEEDTILT-L: the tilt with 2027 weights from the expanding coefficients on every target week ending before 2027-01-01 of the
    merged panel; D = net Sharpe(tilt) - net Sharpe(V11) on the window's sessions vs 30 random-weight (2027 only) placebo worlds (raw and
    centred) and the pair's centred stationary bootstrap (mean block 65 sessions, 2,000); supports iff D > hi; contradicts iff D < lo.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-12-31")
NEED_END = pd.Timestamp("2027-12-24")
READ_FROM = pd.Timestamp("2028-01-15")
MIN_WEEKS = 40


def read(as_of: str | None = None) -> dict:
    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"FUTHZ-L: refuses before {READ_FROM.date()}")
    from ai_trader.research.trendhs import panel as TP
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    P = C.weekly_panel(pre, names=list(pre.names))
    Y = C.target(P["Z"])
    td = C.target_dates(P["dates"])
    rows = np.asarray((td >= W0) & (td <= W1))
    if pre.dates[-1] < NEED_END or rows.sum() < MIN_WEEKS:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    rng = np.random.default_rng(C.SEED + 2027)
    W = len(P["dates"])
    out = {"as_of": str(as_of.date()), "panel_end": str(pre.dates[-1].date()), "weeks": int(rows.sum())}
    # MEC-FUT-TSMTERM-L
    Xs = {L: C.regressor(P["Z"], L, "sign") for L in C.LAGS}
    cr = {"W": rows}
    sh = C.shift_family(Xs, Y, cr, rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200))
    fl = C.signflip_family(Xs, Y, cr, C.sign_signs(W, 200, rng))
    pl = C.planted_family(Xs, Y, cr, rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200), {52: C.PLANT_B52})
    tsm = {}
    for L in C.TEST_LAGS:
        b = C.fe_b(Xs[L], Y, rows)
        fams = {"shift": sh[L]["W"], "flip": fl[L]["W"], "planted": pl[L]["W"],
                "wboot": C.week_boot(Xs[L], Y, rows, 1000, rng), "mboot": C.market_boot(Xs[L], Y, rows, 1000, rng)}
        lo, hi, _ = C.lines_from(fams, {"planted", "wboot", "mboot"})
        tsm[str(L)] = {"b": b, "lo": lo, "hi": hi}
    cond = {L: (tsm[str(L)]["b"] > tsm[str(L)]["hi"]) if L in C.SLOW else (tsm[str(L)]["b"] < tsm[str(L)]["lo"]) for L in C.TEST_LAGS}
    up = tsm["1"]["b"] > tsm["1"]["hi"] and tsm["4"]["b"] > tsm["4"]["hi"]
    out["MEC-FUT-TSMTERM-L"] = {"verdict": "supports" if all(cond.values()) else ("contradicts" if up else "inconclusive"), "lags": tsm}
    # DIR-FUT-WKREV-L
    sig = -C.regressor(P["Z"], 4, "sign")
    wmask = lambda s: s[(s.index >= W0) & (s.index <= W1)].dropna()
    S = C.sharpe_w(wmask(C.wkrev_book(P, sig)["net"]).to_numpy())
    shw = [C.sharpe_w(wmask(C.wkrev_book(P, np.roll(sig, int(s), axis=0))["net"]).to_numpy())
           for s in rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200)]
    Sg = C.sign_signs(W, 200, rng)
    flw = [C.sharpe_w(wmask(C.wkrev_book(P, sig * Sg[j][:, None])["net"]).to_numpy()) for j in range(200)]
    bt = C.boot_sharpe_centred(wmask(C.wkrev_book(P, sig)["net"]).to_numpy(), C.N_BOOT, rng)
    lo, hi, _ = C.lines_from({"shift": shw, "flip": flw, "boot": bt}, {"boot"})
    out["DIR-FUT-WKREV-L"] = {"verdict": "supports" if (S > 0 and S > hi) else ("contradicts" if S < lo else "inconclusive"),
                              "sharpe": S, "lo": lo, "hi": hi}
    # OVL-V11-SPEEDTILT-L
    fr, _meta, _fx, _rf = TP.inputs("forward")
    raws = C.speed_raw(fr, list(pre.names))
    yw = {y: C.tilt_weights(C.expanding_coefs(P, y)) for y in range(2010, 2028)}
    off = F.simulate(pre, M, SIGNAL=F.signals(pre, M))["net"]

    def d_of(wmap):
        pe = C.tilted_pre(pre, raws, wmap)
        x = F.simulate(pe, M, SIGNAL=F.signals(pe, M))["net"]
        j = pd.concat({"t": x, "v": off}, axis=1).dropna()
        return j[(j.index >= W0) & (j.index <= W1)]

    j = d_of(yw)
    D = C.sharpe_d(j["t"]) - C.sharpe_d(j["v"])
    plc = []
    for _ in range(30):
        wm = dict(yw)
        wm[2027] = rng.dirichlet(np.ones(3))
        jj = d_of(wm)
        plc.append(C.sharpe_d(jj["t"]) - C.sharpe_d(jj["v"]))
    a = j.to_numpy()
    idx = C.sb_index(len(a), C.N_BOOT, 65.0, rng)
    bs = np.array([C.sharpe_d(a[i][:, 0]) - C.sharpe_d(a[i][:, 1]) for i in idx]) - D
    lo, hi, _ = C.lines_from({"placebo": plc, "placebo_c": plc, "boot": bs}, {"placebo_c", "boot"})
    out["OVL-V11-SPEEDTILT-L"] = {"verdict": "supports" if D > hi else ("contradicts" if D < lo else "inconclusive"), "D": D,
                                  "lo": lo, "hi": hi, "weights_2027": list(yw[2027])}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
