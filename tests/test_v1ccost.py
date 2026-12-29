"""V1CCOST offline tests: funding primitives (sign, window, price), the trend-side daily series, inference helpers and
guards. No lake, no network."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.v1ccost import common as C

H = C.H1
D = C.DAY


def test_c_rt_matches_live_net_r_denominator():
    from ai_trader.agent import trend_sleeves as TS

    costs = {"maker": 2.0, "taker": 5.5, "slip": 2.0, "peg_slip": 1.3}
    assert abs(C.C_RT - 10.8e-4) < 1e-15
    e, s = 250.0, 240.0
    assert abs(TS.net_r(1, e, s, e, "peg", costs) - (-C.C_RT * e) / (abs(e - s) + e * C.C_RT)) < 1e-15


def test_sign_long_pays_positive_rate_short_receives():
    assert C.funding_cost_frac(1, np.array([1e-4]), np.array([100.0]), 100.0) == pytest.approx(1e-4)
    assert C.funding_cost_frac(-1, np.array([1e-4]), np.array([100.0]), 100.0) == pytest.approx(-1e-4)
    assert C.funding_cost_frac(-1, np.array([-2e-4]), np.array([100.0]), 100.0) == pytest.approx(2e-4)


def test_funding_scales_with_price_at_settlement():
    # price doubled since entry: the position value (qty x mark) doubled, so does the payment per entry notional
    assert C.funding_cost_frac(1, np.array([1e-4]), np.array([200.0]), 100.0) == pytest.approx(2e-4)


def test_funding_r_uses_net_r_denominator():
    v = C.funding_r(1, 100.0, 95.0, np.array([1e-4, 1e-4]), np.array([100.0, 100.0]))
    assert v == pytest.approx(2e-4 * 100.0 / (5.0 + 100.0 * C.C_RT))
    assert C.funding_r(1, 100.0, 100.0, np.array([1e-4]), np.array([100.0])) == pytest.approx(1e-4 / C.C_RT)
    assert C.funding_r(1, 100.0, 95.0, np.zeros(0), np.zeros(0)) == 0.0


def test_window_rules():
    st = np.array([0, 8, 16, 24, 32]) * H
    # signal exit at 16h: settlements in (0, 16] -> 8h and 16h
    a, b = C.settle_slice(st, 0, C.window_end(16 * H, "signal"))
    assert (a, b) == (1, 3)
    # stop exit recorded at 17h (end of the 16h bar): the 16h settlement (bar open) is paid
    a, b = C.settle_slice(st, 0, C.window_end(17 * H, "stop"))
    assert (a, b) == (1, 3)
    # stop exit recorded at 16h (end of the 15h bar): the 16h settlement is not paid
    a, b = C.settle_slice(st, 0, C.window_end(16 * H, "stop"))
    assert (a, b) == (1, 2)
    # entry at a settlement instant: that settlement is not paid
    a, b = C.settle_slice(st, 8 * H, C.window_end(8 * H + 1 * H, "stop"))
    assert b - a == 0


def test_price_at_exact_and_fallback():
    st = np.array([8, 16, 24]) * H
    tc = np.array([8, 15]) * H
    px, ex = C.price_at(st, tc, np.array([10.0, 11.0]))
    assert px.tolist() == [10.0, 11.0, 11.0]
    assert ex.tolist() == [True, False, False]
    px, ex = C.price_at(np.array([1 * H]), tc, np.array([10.0, 11.0]))
    assert np.isnan(px[0]) and not ex[0]


def test_trend_side_daily_no_lookahead_and_sign():
    days = np.arange(40) * D
    close = np.linspace(100, 140, 40)                      # rising: trend sign +1 from day 31
    st = np.concatenate([[d + 8 * H, d + 16 * H, d + 24 * H] for d in days])
    rates = np.full(len(st), 1e-4)
    x = C.trend_side_daily(days, close, st, rates, lag_days=30)
    assert x["day"][0] == 31 * D                           # needs closes of days t-1 and t-31
    assert np.all(x["sign"] == 1)
    assert np.allclose(x["funding"], 3e-4)                 # 08, 16 and 24h settlements in (D_t, D_t + 1 day]
    assert np.allclose(x["paid"], 3e-4)
    # a price spike on day 35 itself must not change day 35's sign (sign uses closes up to day 34)
    c2 = close.copy()
    c2[35] = 1.0
    y = C.trend_side_daily(days, c2, st, rates, lag_days=30)
    assert y["sign"][y["day"] == 35 * D][0] == 1
    # falling trend: a long-paying positive rate is RECEIVED by the trend-side (short) position
    z = C.trend_side_daily(days, close[::-1].copy(), st, rates, lag_days=30)
    assert np.all(z["sign"] == -1) and np.all(z["paid"] < 0)


def test_trend_side_daily_skips_days_without_settlements():
    days = np.arange(40) * D
    close = np.linspace(100, 140, 40)
    st = np.array([35 * D + 8 * H])
    x = C.trend_side_daily(days, close, st, np.array([1e-4]))
    assert x["day"].tolist() == [35 * D]


def test_stationary_bootstrap_constant_and_floor():
    s = np.full(20, 5.0)
    n = np.full(20, 5.0)
    d = C.stationary_boot_means(s, n, reps=500)
    assert np.allclose(d, 1.0)
    assert C.p_ge_boot(d, 0.0) == pytest.approx(1 / 501)


def test_stationary_bootstrap_unbiased_mean():
    rng = np.random.default_rng(3)
    y = rng.normal(0.01, 0.05, 2000)
    wk = np.sort(rng.integers(0, 200, 2000))
    _ws, s, n = C.week_series(y, wk)
    d = C.stationary_boot_means(s, n, reps=1000)
    assert abs(np.nanmean(d) - y.mean()) < 0.003


def test_week_series_keeps_empty_weeks():
    ws, s, n = C.week_series(np.array([1.0, 2.0, 3.0]), np.array([10, 10, 13]))
    assert ws.tolist() == [10, 11, 12, 13]
    assert s.tolist() == [3.0, 0.0, 0.0, 3.0]
    assert n.tolist() == [2.0, 0.0, 0.0, 1.0]


def test_er_segment_rules():
    big = C.er_segment_test(np.full(100, 0.05), np.repeat(np.arange(20), 5))
    assert big["pass"] and not big["contra"] and big["p_gt0"] == pytest.approx(1 / 2001)
    small = C.er_segment_test(np.full(100, 0.005), np.repeat(np.arange(20), 5))
    assert small["contra"] and not small["pass"]
    assert C.er_segment_test(np.zeros(0), np.zeros(0))["n"] == 0


def test_cr1_matches_hand_computation():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    g = np.array([0, 0, 1, 1])
    c = C.cr1_mean(y, g)
    e = np.array([-2.0, 2.0])
    assert c["se"] == pytest.approx(math.sqrt((e @ e) / 16 * 2))


def test_partial_spearman_and_trait_test():
    rng = np.random.default_rng(7)
    n = 300
    m1, m2 = rng.normal(size=n), rng.normal(size=n)
    a = rng.normal(size=n)
    t = C.trait_test(a, a + 0.5 * rng.normal(size=n), m1, m2, reps=500)
    assert t["rho"] > 0.7 and t["pass"] and not t["contra"]
    t0 = C.trait_test(rng.normal(size=n), rng.normal(size=n), m1, m2, reps=500)
    assert not t0["pass"] and t0["contra"]
    # a common scale (d driven only by m) is removed by the control
    m = np.exp(rng.normal(size=n))
    r = C.partial_spearman(m + 1e-9 * rng.normal(size=n), m + 1e-9 * rng.normal(size=n), np.column_stack([m, m]))
    assert r is None or abs(r) < 0.2
    assert C.trait_test(np.ones(3), np.ones(3), np.ones(3), np.ones(3))["rho"] is None


def test_holm_and_sidak():
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h == {"a": 0.02, "b": 0.04}
    assert C.sidak(0.01, 1) == pytest.approx(0.01)
    assert C.sidak(None, 5) is None


def test_guard_refuses_outside_output_dir(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "config" / "risk.yaml")
    assert str(C.guard(C.OUT / "x.json")).replace("\\", "/").endswith("data/research/v1ccost/x.json")


def test_halves_and_cutoff_fixed():
    assert C.HALVES["IS"][1][1] == C.CUT == C.HALVES["HO"][0][0]
    assert C.HALVES["IS"][0][1] == C.HALVES["IS"][1][0]
    assert C.HALVES["HO"][0][1] == C.HALVES["HO"][1][0]
