"""STOPTAPE unit tests (offline, synthetic data only)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.stoptape import common as C
from ai_trader.research.stoptape import data as D
from ai_trader.research.stoptape import run as R


def test_slip_sign_and_fallback():
    # long (sell stop below 100): a fill at 99 is 1e4 ln(100/99) worse
    assert C.slip_bp(np.array([99.0]), np.array([100.0]), np.array([1]))[0] == pytest.approx(1e4 * np.log(100 / 99))
    # short (buy stop above 100): a fill at 101 is worse
    assert C.slip_bp(np.array([101.0]), np.array([100.0]), np.array([-1]))[0] == pytest.approx(1e4 * np.log(1.01))
    s = C.tape_slip(np.array([np.nan, 99.9, 99.0]), np.array([98.0, 99.0, np.nan]), np.array([0.0, 50.0, -3.0]),
                    np.array([100.0] * 3), np.array([1, 1, 1]))
    assert s[0] == pytest.approx(1e4 * np.log(100 / 98))       # px_q NaN -> worst_3000
    assert s[1] == 50.0                                          # beyond_300 worse than the walk
    assert s[2] == pytest.approx(1e4 * np.log(100 / 99))        # walk worse than beyond_300
    assert np.isnan(C.tape_slip(np.array([np.nan]), np.array([np.nan]), np.array([np.nan]), np.array([1.0]), np.array([1]))[0])


def test_budget_rule():
    assert C.budget_from_bounds({"A": 24.9, "B": 25.0}) == 25.0
    assert C.budget_from_bounds({"A": 25.1, "B": 10.0}) == 35.0
    assert C.budget_from_bounds({"A": 44.0, "B": 36.0}) == 45.0
    assert C.budget_from_bounds({"A": 60.5, "B": 1.0}) is None
    assert C.budget_from_bounds({"A": float("nan"), "B": 1.0}) is None
    r = C.apply_rule({"A": 30.0, "B": 20.0}, {"A": 34.0, "B": 36.0})
    assert (r["budget_tape"], r["budget"], r["mark_step_up"]) == (35.0, 45.0, True)
    r = C.apply_rule({"A": 30.0, "B": 20.0}, {"A": 34.0, "B": 35.0})
    assert (r["budget"], r["mark_step_up"]) == (35.0, False)
    assert C.apply_rule({"A": 59.0}, {"A": 61.0})["above_grid"]
    assert C.step_up(25.0) == 35.0 and C.step_up(60.0) is None


def test_bootstrap_p_floor_and_direction():
    d = np.full(2000, 40.0)
    assert C.p_gt_boot(d, 25.0) == pytest.approx(1 / 2001)
    assert C.p_lt_boot(d, 25.0) == 1.0
    assert C.p_gt_boot(np.array([]), 1.0) is None


def test_day_blocks_keep_days_whole():
    g = np.repeat([1, 2, 3], [5, 1, 2])
    for idx in C.day_index_draws(g, reps=20, seed=1):
        vals, counts = np.unique(g[idx], return_counts=True)
        sizes = {1: 5, 2: 1, 3: 2}
        assert all(c % sizes[v] == 0 for v, c in zip(vals, counts))
        assert len(np.unique(idx[g[idx] == 1])) in (0, 5)


def test_woodruff_and_analytic():
    rng = np.random.default_rng(0)
    x = rng.standard_t(3, 20_000) * 5
    days = np.repeat(np.arange(20), 1000)
    w = C.woodruff(x, days)
    assert w["lo"] <= w["point"] <= w["hi"]
    q = w["point"]
    a_hi = C.analytic_q_p(x, days, q - 5.0)        # true p99 is well above q - 5
    a_lo = C.analytic_q_p(x, days, q + 5.0)
    assert a_hi["p_gt"] < 0.05 and a_lo["p_lt"] < 0.05
    assert C.woodruff(np.arange(5.0), np.zeros(5))["point"] is None


def test_q_test_and_diff_test():
    rng = np.random.default_rng(1)
    x = rng.exponential(5, 30_000)
    days = np.repeat(np.arange(30), 1000)
    t = R.q_test(x, days, thr=5.0)                  # p99 of exp(5) is about 23 > 5
    assert t["p_gt"] == pytest.approx(1 / 2001) and t["lo5"] <= t["point"] <= t["hi95"]
    y = x + 10.0
    d = R.diff_test(y, days, x, days, thr=5.0, upper=True, seed=2)
    assert d["est"] == pytest.approx(10.0) and d["p_dir"] < 0.05
    d2 = R.diff_test(y, days, x, days, thr=15.0, upper=False, seed=3)
    assert d2["p_dir"] < 0.05


def test_mark_cross_minutes():
    mk = pl.DataFrame({"ts": [0, 60_000, 120_000], "high": [101.0, 101.0, 103.0], "low": [99.5, 98.0, 99.0]})
    ev = pl.DataFrame({"t_trig": [10_000, 10_000, 70_000, 10_000], "level": [99.0, 99.6, 102.0, 105.0], "side": [1, 1, -1, -1]})
    m = D.mark_cross(ev, mk)
    # long level 99: minute 0 low 99.5 > 99, minute 1 low 98 <= 99 -> 60_000
    # long level 99.6: minute 0 low 99.5 <= 99.6 -> 0
    # short level 102 triggered at 70 s: minute 1 high 101 < 102, minute 2 high 103 >= 102 -> 120_000
    # short level 105: no cross -> -1
    assert m.tolist() == [60_000, 0, 120_000, -1]


def test_upper_bracket_window_and_walk():
    c3 = pl.DataFrame({"ms": [0, 3000, 6000, 9000, 60_000, 63_000], "low": [99.0, 98.0, np.nan, 97.0, 90.0, 80.0],
                       "high": [100.0] * 6, "db25": [1e9] * 6, "da25": [1e9] * 6})
    ev = pl.DataFrame({"ms_j": [0], "side": [1], "level": [100.0], "q": [100.0]})
    ub = D.upper_bracket(ev, np.array([0]), c3)        # mark crossed in minute 0: window [0, 60 s) -> worst low 97
    assert ub[0] == pytest.approx(1e4 * np.log(100 / 97) + 12.5 * 100 / 1e9)
    ub2 = D.upper_bracket(ev, np.array([60_000]), c3)  # minute 1: window [0, 120 s) -> worst low 80
    assert ub2[0] == pytest.approx(1e4 * np.log(100 / 80) + 12.5 * 100 / 1e9)


def test_part_and_verdict_helpers():
    assert C.part_of(np.array([C.SPLIT_MS - 1, C.SPLIT_MS])).tolist() == ["A", "B"]
    assert C.overall("supports", "supports") == "supports"
    assert C.overall("supports", "contradicts") == "contradicts"
    assert C.part_verdict(0.01, 0.9) == "supports" and C.part_verdict(0.9, 0.01) == "contradicts"
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04) and h["c"] is None
    assert R._nz(0.0) == 0.0 and R._nz(None) == 1.0


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.json")
    assert "SPYUSDT" in C.REFUSED
