"""Unit tests for the IX program (inference helpers, grid mechanics, impact profile fit, signals)."""

import numpy as np
import pandas as pd

from ai_trader.research.ix import common as C
from ai_trader.research.ix import grid as G
from ai_trader.research.ix import impact as I
from ai_trader.research.ix import trend as T


def test_nw_and_holm():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1, 400)
    r = C.nw(x, 5)
    assert r["t"] > 3 and r["p_gt"] < 0.01 and abs(r["p_gt"] + r["p_lt"] - 1) < 1e-9
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == 0.03 and h["b"] == 0.08 and h["c"] == 0.5


def test_deflated_sharpe_falls_with_trials():
    assert C.deflated_sharpe(0.1, 500, 1) > C.deflated_sharpe(0.1, 500, 240)


def test_blocks():
    b = C.block(pd.DatetimeIndex(["2026-06-30", "2026-07-01", "2026-11-13 23:59", "2026-11-14"], tz="UTC"))
    assert list(b) == ["ins", "disc", "disc", "val"]


def _path(prices):
    p = np.asarray(prices, dtype=float)
    return p, p * 1.0005, p * 0.9995, p


def test_grid_round_trip_and_stop():
    # price rises through level 1 then falls through its buy-back: one maker round trip, no stop
    o, h, l, c = _path([100, 100.6, 101.2, 100.2, 99.5, 99.0] + [99.0] * 10)
    ses = {"close": 100.0, "centre": np.log(100.0), "sig_h": 0.01}
    r = G.sim_one(o, h, l, c, np.array([], int), np.array([]), ses, k=1.0, m=1.0, J=3, hs_bp=1.0)
    assert r["fills"] >= 1 and not r["stopped"] and r["pnl"] > 0
    # squeeze through the stop: every level fills, closed at the stop bar's high; loss
    o, h, l, c = _path([100, 101, 102, 103, 104.5, 106, 107] + [107] * 5)
    r = G.sim_one(o, h, l, c, np.array([], int), np.array([]), ses, k=1.0, m=1.0, J=3, hs_bp=1.0)
    assert r["stopped"] and r["pnl"] < -0.02


def test_impact_profile_recovers_delta():
    rng = np.random.default_rng(1)
    x = rng.standard_t(3, 20000) * 2
    y = 0.6 * np.sign(x) * np.abs(x) ** 0.4 + rng.normal(0, 0.5, len(x))
    day = np.repeat(np.arange(10), 2000)
    d, lam = I._best_delta(I._day_sums(y, x, day))
    assert abs(d - 0.4) < 0.05 and abs(lam - 0.6) < 0.05


def test_breakout_signal_uses_previous_bars_only():
    idx = pd.date_range("2026-06-01", periods=200, freq="1min", tz="UTC")
    c = np.r_[np.full(100, 10.0), np.full(100, 11.0)]
    d = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "turnover": 1.0}, index=idx)
    A = T.signals(d)
    assert A["sig"]["BRK15"][100] == 1 and A["sig"]["BRK15"][99] == 0 and A["sig"]["BRK15"][120] == 0
