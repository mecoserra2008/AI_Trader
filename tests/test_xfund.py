"""XFUND offline tests: settlement windows, exact-time closes, the point-in-time sign, the pair payment and its costs,
the CME front-expiry / tau rule, the HAC regression and the roll-aware mark-to-market."""

from __future__ import annotations

from datetime import date, datetime, time

import numpy as np
import polars as pl
import pytest

from ai_trader.research.payscan import common as C
from ai_trader.research.xfund import cme as CM
from ai_trader.research.xfund import data as XD
from ai_trader.research.xfund import xvenue as XV

H, DAY = C.H, C.DAY


def test_window_sum_assigns_settlements_to_0100_windows():
    d0 = 20000
    t01 = (np.arange(d0, d0 + 3) * DAY + H).astype(np.int64)
    ft = np.array([d0 * DAY, d0 * DAY + H, d0 * DAY + 8 * H, (d0 + 1) * DAY, (d0 + 1) * DAY + H, (d0 + 1) * DAY + 2 * H], np.int64)
    fr = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    S, N = XD.window_sum(ft, fr, t01)
    # 00:00 d0 is before the first window; 01:00 d0 is the previous window's end; (01:00 d0, 01:00 d0+1] = 08:00, 00:00, 01:00
    assert S.tolist() == [4.0 + 8.0 + 16.0, 32.0, 0.0]
    assert N.tolist() == [3, 1, 0]


def test_at_times_exact_close_only():
    ce = np.array([10, 20, 30], np.int64)
    px = np.array([1.0, 2.0, 3.0])
    assert np.allclose(XD.at_times(ce, px, np.array([20, 25, 30, 40])), [2.0, np.nan, 3.0, np.nan], equal_nan=True)
    assert np.isnan(XD.at_times(np.zeros(0, np.int64), np.zeros(0), np.array([5]))).all()


def test_trailing_sign_is_point_in_time():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 1, (60, 3))
    a, _ = XV.trailing_sign(s, 7, 5)
    s2 = s.copy()
    s2[40:] += 100.0
    b, _ = XV.trailing_sign(s2, 7, 5)
    assert (a[:41] == b[:41]).all()            # row 40 uses rows 33..39 only
    assert (a[:5] == 0).all()                  # fewer than 5 valid days -> flat
    assert np.sign(s[0:7, 1].mean()) == a[7, 1]


def _panel(D=12, K=1, s_by=0.001, s_bn=0.0):
    days = np.arange(20000, 20000 + D)
    P = {"days": days, "syms": np.array([f"C{k}" for k in range(K)]),
         "PBY": np.full((D, K), 100.0), "PBN": np.full((D, K), 100.0),
         "FBY": np.full((D, K), s_by), "FBN": np.full((D, K), s_bn),
         "nBY": np.ones((D, K), np.int16), "nBN": np.ones((D, K), np.int16), "TURN": np.full((D, K), 200e6)}
    return P


def test_core_payment_sign_and_costs():
    P = _panel()
    P["PBN"][9, 0] = 101.0                     # Binance up 1 % from day 8 to 9, back on day 10
    R = XV.core(P, "trail7")
    c = XV.BY_TAKER + XV.BN_TAKER + 2 * 2e-4   # tier 1 on both venues
    assert R["sign"][5, 0] == 1 and R["sign"][4, 0] == 0     # 5 valid trailing days needed
    assert not R["ok"][4, 0] and R["ok"][5, 0]
    # funding: Bybit pays 10 bp more -> short Bybit, long Binance: +10 bp a day
    assert R["fund"][7, 0] == pytest.approx(0.001)
    # day 8 -> 9: long Binance gains 1 % (simple return), short Bybit flat
    assert R["basis"][8, 0] == pytest.approx(0.01)
    assert R["basis"][9, 0] == pytest.approx(100 / 101 - 1)
    # entry cost on the first held day (|0 -> 1| = 1 unit per venue); no cost while held
    assert R["cost"][5, 0] == pytest.approx(c)
    assert R["cost"][7, 0] == pytest.approx(0.0)
    assert R["cost"][10, 0] == pytest.approx(0.0)
    assert R["crt"][5, 0] == pytest.approx(2 * c)
    # rebalancing on a basis move
    assert R["cost"][8, 0] == pytest.approx(0.01 / 2 * c)


def test_core_flip_costs_two_units_and_oracle_sign():
    P = _panel(D=20)
    P["FBY"][:, 0] = np.r_[np.full(10, 0.001), np.full(10, -0.001)]
    R = XV.core(P, "trail7")
    c = XV.BY_TAKER + XV.BN_TAKER + 2 * 2e-4
    flips = np.flatnonzero(np.diff(R["sign"][:, 0]) == -2) + 1
    assert len(flips) == 1
    assert R["cost"][flips[0], 0] == pytest.approx(2 * c)
    Ro = XV.core(P, "oracle")
    assert np.nanmin(Ro["fund"][:, 0]) == pytest.approx(0.001)  # the oracle always collects |s|


def test_guard_and_missing_funding_invalidate():
    P = _panel()
    P["PBN"][8, 0] = 110.0                     # |ln| > 5 % -> days 7 and 8 invalid (needs d and d+1)
    P["nBN"][10, 0] = 0
    R = XV.core(P, "trail7")
    assert not R["ok"][7, 0] and not R["ok"][8, 0] and not R["ok"][10, 0] and R["ok"][9, 0]


def test_xs_needs_three_names():
    x = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, np.nan]])
    ok = np.isfinite(x)
    m, n = XV.xs(x, ok)
    assert m[0] == pytest.approx(2.0) and np.isnan(m[1]) and n.tolist() == [3, 2]


def test_front_expiry_and_tau():
    assert CM.front_expiry(date(2025, 3, 3)) == date(2025, 3, 28)
    assert CM.front_expiry(date(2025, 3, 28)) == date(2025, 4, 25)       # strictly after the trade date
    assert CM.front_expiry(date(2025, 12, 30)) == date(2026, 1, 30)
    t = CM.ms(datetime.combine(date(2025, 3, 21), time(15), CM.CT))
    te = CM.ms(datetime.combine(date(2025, 3, 28), time(16), CM.LON))
    assert (te - t) / DAY == pytest.approx(7 - 4 / 24)                    # 20:00 UTC (CDT) -> 16:00 UTC (GMT)


def test_hac_ols_recovers_beta():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 2))
    y = 0.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(size=3000)
    r = CM._hac_ols(y, X, 5)
    assert r["b"][0] == pytest.approx(2.0, abs=0.08) and r["b"][1] == pytest.approx(-1.0, abs=0.08)
    assert r["t_hac"][0] > 30


def test_mtm_skips_rolls():
    o = pl.DataFrame({"S": [100.0, 101.0, 102.0, 103.0], "F": [101.0, 102.0, 104.0, 104.5],
                      "E": [date(2025, 1, 31), date(2025, 1, 31), date(2025, 2, 28), date(2025, 2, 28)]})
    m = CM._mtm(o, "S")
    assert np.isfinite(m[0]) and np.isnan(m[1]) and np.isfinite(m[2]) and np.isnan(m[3])
    assert m[0] == pytest.approx(np.log(101 / 102) - np.log(100 / 101))
