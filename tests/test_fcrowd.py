"""FCROWD offline tests: the card's funding percentile replica (window, ties, minimum prints, known only after settlement), the
trigger side, funding paid in R, per-trade exit marks, the tighten arm and the placebo shift (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ai_trader.research.fcrowd import common as C
from ai_trader.research.fcrowd import premise as P

H = C.H1
T0 = C.ms(2023, 1, 1)
COSTS = {"maker": 2.0, "peg_slip": 0.0, "taker": 5.5, "slip": 1.0}


def _fu(n: int, step_h: int = 8, rate=None, lag_ms: int = 3):
    ts = T0 + np.arange(n, dtype=np.int64) * step_h * H
    r = np.full(n, 1e-4) if rate is None else np.asarray(rate, float)
    return {"ts": ts, "known": np.maximum(ts + lag_ms, ts + 1), "rate": r, "interval_h": np.full(n, step_h)}


def test_pct_window_ties_and_pit():
    fu = _fu(300, rate=np.r_[np.linspace(-1e-4, 0.0, 250), np.full(50, 1e-4)])
    t = fu["ts"][-1] + 4 * H                                          # 4 h after the last print
    p = C.pct_at(fu, np.asarray([t]))[0]
    assert p == 1.0                                                   # ties at the base rate count as <=: p100
    # known only after settlement: at the close equal to a settlement instant the print settling then is not used
    fu2 = _fu(20, rate=np.r_[np.full(19, 0.0), 1e-3])
    at = fu2["ts"][-1]
    assert C.pct_at(fu2, np.asarray([at]))[0] == 1.0                  # last known print is 0.0 (ties: all <=)
    assert C.pct_at(fu2, np.asarray([at + 1000]))[0] == 1.0           # the 1e-3 print is now the max
    fu3 = _fu(20, rate=np.r_[np.full(19, 1e-3), 0.0])
    assert abs(C.pct_at(fu3, np.asarray([fu3["ts"][-1] + 1000]))[0] - round(1 / 20, 3)) < 1e-12
    # fewer than 5 prints -> NaN
    assert np.isnan(C.pct_at(_fu(4), np.asarray([T0 + 40 * H]))[0])


def test_pct_uses_last_200_prints_and_90_days():
    r = np.r_[np.full(100, 5e-4), np.linspace(-1e-4, 1e-4, 200)]      # the 100 oldest prints are higher than everything later
    fu = _fu(300, rate=r)
    t = fu["ts"][-1] + 1000
    assert C.pct_at(fu, np.asarray([t]))[0] == 1.0                    # last 200 only (66.7 d at 8 h): the old highs are out
    assert C.pct_at(fu, np.asarray([t]), n_prints=None, win_days=200.0)[0] < 1.0   # literal long window keeps them


def test_pct_equals_frozen_funding_features():
    from ai_trader.desk import challenge as CH

    rng = np.random.default_rng(1)
    fu = _fu(400, rate=np.round(rng.normal(0, 1e-4, 400), 6))
    for t in fu["ts"][[50, 120, 250, 399]] + 4 * H:
        j = int(np.searchsorted(fu["known"], t, side="right"))
        i = max(0, j - 200)
        ff = CH.funding_features(P._frame(fu["ts"][i:j], fu["known"][i:j], fu["rate"][i:j]), datetime.fromtimestamp(t / 1000, UTC))
        assert ff["pct"] == C.pct_at(fu, np.asarray([t]))[0]


def test_crowded_sides():
    p = np.array([0.05, 0.10, 0.5, 0.90, 1.0, np.nan])
    assert C.crowded(p, 1).tolist() == [False, False, False, True, True, False]
    assert C.crowded(p, -1).tolist() == [True, True, False, False, False, False]


def _path(n: int, px=100.0):
    ts = T0 + np.arange(n, dtype=np.int64) * H
    c = np.full(n, px)
    return {"ts": ts, "o": c.copy(), "h": c + 0.5, "l": c - 0.5, "c": c}


def test_funding_cum_r_sign_and_window():
    path = _path(200)
    fu = _fu(30, rate=np.full(30, 1e-4))
    tr = {"side": 1, "entry_ms": int(fu["ts"][1]), "entry": 100.0, "stop": 96.0}
    den = 4.0
    cum = C.funding_cum_r(fu, path, tr, np.asarray([fu["ts"][1], fu["ts"][2], fu["ts"][4]]), den)
    # entry exactly at a settlement: not charged; each later settlement costs 1e-4 x 100 / 4 = 0.0025 R for a long
    assert np.allclose(cum, [0.0, -0.0025, -0.0075])
    tr_s = {**tr, "side": -1}
    assert np.allclose(C.funding_cum_r(fu, path, tr_s, np.asarray([fu["ts"][4]]), den), [0.0075])


def test_trade_marks_and_exit_r():
    path = _path(400)
    cm = T0 + np.arange(4, 400, 4, dtype=np.int64) * H                # 4h closes
    close = np.full(len(cm), 100.0)
    close[5:] = 104.0
    d = {"close_ms": cm, "close": close, "sigma": np.full(len(cm), 0.01), "s": np.zeros(len(cm)), "path": path}
    tr = {"symbol": "X", "side": 1, "entry_ms": int(cm[2]), "entry": 100.0, "stop": 96.0, "exit_ms": int(cm[10]), "net_r": 0.9}
    mk = C.trade_marks(tr, d, None, COSTS)
    assert mk["t"].tolist() == cm[3:10].tolist()                       # strictly after entry, strictly before the own exit
    assert C.exit_r(mk, None) == 0.9
    assert mk["r_px"][3] > 0.9 and mk["r_px"][0] < 0
    assert C.first_fire(np.array([False, False, True, True])) == 2 and C.first_fire(np.zeros(3, bool)) is None


def test_tighten_r():
    path = _path(400)
    path["l"][60] = 97.0                                              # a dip to 97 in the bar opening at T0 + 60 h
    cm = T0 + np.arange(4, 400, 4, dtype=np.int64) * H
    d = {"close_ms": cm, "close": np.full(len(cm), 100.0), "sigma": np.full(len(cm), 0.01), "s": np.zeros(len(cm)), "path": path}
    tr = {"symbol": "X", "side": 1, "entry_ms": int(cm[2]), "entry": 100.0, "stop": 96.0, "exit_ms": int(cm[40]), "net_r": 0.0}
    mk = C.trade_marks(tr, d, None, COSTS)
    r, hit = C.tighten_r(tr, d, mk, 0, None, COSTS)                    # new stop 100 x exp(-0.02) = 98.02 > 96 -> hit at the dip
    assert hit and r < 0
    r2, hit2 = C.tighten_r(tr, d, mk, None, None, COSTS)
    assert not hit2 and r2 == 0.0


def test_placebo_shift_keeps_firing_count():
    st = {"symbols": ["X"]}
    pct = {"X": np.r_[np.nan, np.nan, np.linspace(0, 1, 60)]}
    rows = [{"tr": {"symbol": "X", "side": 1}, "mk": {"idx": np.arange(2, 62)}}]
    f0 = P.placebo_fires(st, rows, pct, 0)
    assert f0[0] is not None and pct["X"][2 + f0[0]] >= 0.9
    f1 = P.placebo_fires(st, rows, pct, 3)                            # 18 bars later in a 60-bar circular span
    assert f1[0] is not None
