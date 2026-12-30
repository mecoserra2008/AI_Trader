"""Offline tests for SWEEP (IDEATION-12 programme 1): the sweep flag, pre-posting counts, window helpers, the trait,
odds-ratio, rate-ratio and forecast estimators, the part rules and the guarded writes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.sweep import common as C


def test_sweep_flag_only_fill_candle_against_side():
    eg = np.array([5, 10, 20], np.int64)
    es = np.array([-1, 1, -1], np.int8)
    side = np.array([1, -1, 1, 1, -1, 1])
    f = np.array([5, 10, 10, -1, 20, 6])
    assert C.sweep_flag(eg, es, side, f).tolist() == [True, True, False, False, False, False]


def test_count_side_window_and_sign():
    eg = np.array([0, 5, 10, 20, 21], np.int64)
    es = np.array([-1, -1, 1, -1, 1], np.int8)
    # buy pegs: adverse = selling events in [i - 100, i - 1]; the decision candle i itself is excluded
    assert C.count_side(eg, es, np.array([1]), np.array([21]), 100, 1, True).tolist() == [3]
    assert C.count_side(eg, es, np.array([1]), np.array([21]), 100, 1, False).tolist() == [1]
    assert C.count_side(eg, es, np.array([-1]), np.array([21]), 100, 1, True).tolist() == [1]
    # last 30 s arm: candles i - 9 .. i
    assert C.count_side(eg, es, np.array([-1, 1]), np.array([21, 21]), 9, 0, True).tolist() == [1, 1]


def test_fill_minute_and_windows():
    f = np.array([-1, 0, 19, 20])
    m = C.fill_minute(f)
    assert m[0] == -1 and m[1] == C.DAY0_MS // C.MIN and m[2] == m[1] and m[3] == m[1] + 1
    s = np.array([100, 200], np.int64)
    assert C.in_sorted(np.array([99, 100, 150, 200, 201]), s).tolist() == [False, True, False, True, False]
    assert C.after_window(np.array([100, 101, 160, 161, 250]), s, 60).tolist() == [False, True, True, False, True]
    assert C.recent_capable(np.array([100], np.int64), np.array([100, 101, 520, 521])).tolist() == [False, True, True, False]


def test_partial_spearman_removes_common_driver():
    rng = np.random.default_rng(1)
    z = rng.normal(size=400)
    a = z + 0.1 * rng.normal(size=400)
    b = z + 0.1 * rng.normal(size=400)
    tier = np.zeros(400, int)
    assert C.spearman(a, b) > 0.9
    assert abs(C.partial_spearman(a, b, z, tier)) < 0.2
    u = rng.normal(size=400)
    a2, b2 = z + u, z + u + 0.05 * rng.normal(size=400)
    assert C.partial_spearman(a2, b2, z, tier) > 0.8


def test_trait_test_and_verdict_on_a_persistent_trait():
    rng = np.random.default_rng(2)
    U, DA, DB = 60, 9, 20
    p = rng.uniform(0.1, 0.4, U)
    NA = rng.integers(20, 40, size=(U, DA)).astype(float)
    NB = rng.integers(20, 40, size=(U, DB)).astype(float)
    SA, SB = rng.binomial(NA.astype(int), p[:, None]).astype(float), rng.binomial(NB.astype(int), p[:, None]).astype(float)
    CsA, CnA = rng.normal(3, 1, size=(U, DA)) * NA, NA.copy()
    shA, shB = SA.sum(1) / NA.sum(1), SB.sum(1) / NB.sum(1)
    cost = CsA.sum(1) / CnA.sum(1)
    tier = rng.integers(0, 3, U)
    t = C.trait_test(shA, shB, cost, tier, SA, NA, SB, NB, CsA, CnA, reps=200)
    v = C.trait_verdict(t)
    assert t["rho"] > 0.8 and t["partial"] > 0.7
    assert v["verdict"] == "supports"
    # no trait: independent shares -> not supported
    q = rng.uniform(0.1, 0.4, U)
    SB2 = rng.binomial(NB.astype(int), q[:, None]).astype(float)
    t2 = C.trait_test(shA, SB2.sum(1) / NB.sum(1), cost, tier, SA, NA, SB2, NB, CsA, CnA, reps=200)
    assert C.trait_verdict(t2)["verdict"] != "supports"


def test_mh_or_and_conditional_logit_agree_on_common_or():
    rng = np.random.default_rng(3)
    a, b, c, d = [], [], [], []
    n1, n0, m = [], [], []
    for _ in range(300):
        p0 = rng.uniform(0.1, 0.4)
        odds1 = 2.0 * p0 / (1 - p0)
        p1 = odds1 / (1 + odds1)
        e, r = rng.integers(20, 60), rng.integers(20, 60)
        x, y = rng.binomial(e, p1), rng.binomial(r, p0)
        a.append(x)
        b.append(e - x)
        c.append(y)
        d.append(r - y)
        n1.append(e)
        n0.append(r)
        m.append(x + y)
    mh = C.mh_or(a, b, c, d)
    cl = C.cl_or(a, n1, n0, m)
    assert abs(math.log(mh["or"]) - math.log(2.0)) < 0.15
    assert abs(math.log(cl["or"]) - math.log(mh["or"])) < 0.05
    assert mh["se_ln"] > 0 and cl["se_ln"] > 0
    dr = C.boot_or_strata(a, b, c, d, reps=300)
    t = C.draw_test(mh["or"], dr, C.H0_OR, C.MAT_OR, True, se_ln=mh["se_ln"])
    assert t["pass"] and not t["contra"]


def test_rr_estimators():
    assert math.isclose(C.mh_rr_cells([10, 20], [100, 100], [5, 10], [100, 100]), 2.0)
    A = np.array([[10.0, 10.0], [20.0, 20.0]])
    N1 = np.full((2, 2), 50.0)
    Cc = np.array([[5.0, 5.0], [10.0, 10.0]])
    N0 = np.full((2, 2), 50.0)
    d = C.boot_rr_daymatrix(A, N1, Cc, N0, reps=50)
    assert np.allclose(d, 2.0)
    d2 = C.boot_rr_cells([10, 10], [50, 50], [5, 5], [50, 50], ["x", "y"], reps=50)
    assert np.allclose(d2, 2.0)


def test_trailing_share_stays_inside_part_and_before_target():
    days = np.array([20, 21, 22, 25, 26])
    s = np.array([1, 2, 3, 4, 5])
    n = np.array([10, 10, 10, 10, 10])
    sh, nn = C.trailing_share(days, s, n, 3, 21)
    assert np.isnan(sh[0]) and np.isnan(sh[1])
    assert sh[2] == pytest.approx(0.2) and nn[2] == 10
    assert sh[3] == pytest.approx(0.3) and nn[3] == 10      # days 22 .. 24 inside [22, 24]
    assert sh[4] == pytest.approx(0.4) and nn[4] == 10      # days 23 .. 25: only day 25 has fills


def test_mae_ratio_days_and_down_rule():
    rng = np.random.default_rng(4)
    day = np.repeat(np.arange(20), 30)
    e1 = rng.normal(0, 0.5, len(day))
    e0 = rng.normal(0, 1.0, len(day))
    r, d, info = C.mae_ratio_days(e1, e0, day, reps=300)
    assert 0.4 < r < 0.6 and info["days"] == 20
    t = C.draw_test(r, d, C.H0_MAE, C.MAT_MAE, up=False, se_ln=info["se_delta"], log_scale=False)
    assert t["pass"] and not t["contra"] and t["p_h0_analytic"] < 0.05


def test_draw_test_contra_and_power():
    d = np.random.default_rng(5).normal(1.2, 0.02, 500)
    t = C.draw_test(1.2, d, C.H0_OR, C.MAT_OR, True, se_ln=0.02)
    assert not t["pass"] and t["contra"]
    assert C.power_z(math.log(2.0), 0.03, math.log(1.1), math.log(1.5)) > 0.99
    assert C.power_z(-1.0, 0.4, -0.3, -1.0, up=False) == pytest.approx(0.5)
    assert 0.8 < C.power_trait(0.6, 62) < 0.9


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_wilson_and_overall():
    lo, hi = C.wilson(20, 100)
    assert lo < 0.2 < hi
    assert C.overall({"A": {"pass": True}, "B": {"pass": True}})[0] == "supports"
    assert C.overall({"A": {"pass": True}, "B": {"contra": True}})[0] == "contradicts"
    assert C.overall({"A": {"pass": True}, "B": {}})[0] == "inconclusive"
