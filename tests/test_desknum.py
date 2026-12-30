"""Offline tests of DESKNUM's statistics and panel mechanics (synthetic data; no lake, no snapshots)."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.desknum import common as C
from ai_trader.research.desknum import data as DA
from ai_trader.research.desknum import premise as PR


def test_parts_and_cut():
    assert C.part_of(C.ms(2026, 11, 15, 16)) == "A"
    assert C.part_of(C.ms(2026, 12, 18, 23, 59)) == "A"
    assert C.part_of(C.ms(2026, 12, 19)) == "B"
    assert C.part_of(C.ms(2026, 12, 30)) is None            # after SNAP_CUT: never used
    assert C.part_of(C.ms(2026, 12, 7), C.IDEATION_PARTS) == "A"


def test_share_interval_and_band_rule():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(12), 400)
    y = (rng.random(len(day)) < 0.2).astype(float)
    r = C.share_interval(y, day, n_boot=500)
    assert abs(r["m"] - 0.2) < 0.02 and r["lb90"] < r["m"] < r["ub90"] and r["days"] == 12
    assert C.band_part_rule(r) == (True, False)              # iid rows: the interval sits inside [0.15, 0.25]
    r1 = C.share_interval(np.ones(len(day)), day, n_boot=200)
    assert C.band_part_rule(r1) == (False, True)             # all misses: fails
    r0 = C.share_interval(np.zeros(len(day)), day, n_boot=200)
    assert C.band_part_rule(r0) == (False, True)             # never misses (over-covers): fails
    few = C.share_interval(y[day < 3], day[day < 3], n_boot=200)
    assert C.band_part_rule(few) == (False, False)           # fewer than MIN_DAYS days: inconclusive
    nan = C.share_interval(np.full(10, np.nan), np.arange(10))
    assert nan["m"] is None and C.band_part_rule(nan) == (False, False)


def test_two_part_verdict():
    assert C.two_part_verdict((True, False), (True, False)) == "supports"
    assert C.two_part_verdict((True, False), (False, False)) == "inconclusive"
    assert C.two_part_verdict((False, True), (True, False)) == "contradicts"
    assert C.two_part_verdict((False, False), (False, True)) == "contradicts"


def test_med_ratio_conventions():
    assert C.med_ratio(np.zeros(3), np.zeros(3)) == 1.0
    assert C.med_ratio(np.ones(3), np.zeros(3)) == math.inf
    assert C.med_ratio(np.array([1.0, 2, 3]), np.array([2.0, 4, 6])) == 0.5


def test_fund_rule_null_and_oracle():
    rng = np.random.default_rng(1)
    n_sym, k = 30, 40
    sym = np.repeat([f"S{i}" for i in range(n_sym)], k)
    last = rng.normal(0, 1e-4, len(sym))
    nxt = last + rng.normal(0, 5e-5, len(sym))
    # copy predictor: R = 1 exactly, neither passes nor fails
    r = C.fund_interval(np.abs(last - nxt), np.abs(last - nxt), sym, n_boot=200)
    assert r["R"] == 1.0 and C.fund_part_rule(r) == (False, False)
    # oracle-ish predictor passes
    pred = nxt + rng.normal(0, 5e-6, len(sym))
    r = C.fund_interval(np.abs(pred - nxt), np.abs(last - nxt), sym, n_boot=200)
    assert r["R"] < 0.3 and C.fund_part_rule(r) == (True, False)
    # noisy predictor fails
    pred = last + rng.normal(0, 2e-4, len(sym))
    r = C.fund_interval(np.abs(pred - nxt), np.abs(last - nxt), sym, n_boot=200)
    assert r["R"] > 1.5 and C.fund_part_rule(r) == (False, True)
    # too few symbols: inconclusive
    m = np.isin(sym, ["S0", "S1", "S2"])
    r = C.fund_interval(np.abs(pred - nxt)[m], np.abs(last - nxt)[m], sym[m], n_boot=50)
    assert C.fund_part_rule(r) == (False, False)


def test_fund_interval_handles_inf_draws():
    sym = np.repeat(["a", "b", "c", "d"], 5)
    ep = np.full(20, 1e-5)
    el = np.where(np.arange(20) < 15, 0.0, 1e-5)
    r = C.fund_interval(ep, el, sym, n_boot=100)
    assert r["R"] == math.inf
    assert not math.isnan(r["lb90"]) and not math.isnan(r["ub90"])          # no inf - inf interpolation


def test_informative_mask():
    pred = np.array([1.0, 1.0, 2.0, 1.0])
    last = np.array([1.0, 1.0, 1.0, 2.0])
    nxt = np.array([1.0, 2.0, 1.0, 2.0])
    assert PR.informative(pred, last, nxt).tolist() == [False, True, True, True]


def test_rel4_basket_and_min_n():
    T0 = C.ms(2026, 12, 1)
    K, S = 10, 6
    Cm = np.full((K, S), 100.0)
    Cm[4] = [110, 100, 100, 100, 100, 100]                 # token 0 up 10 % over [T0, T0 + 4 h]
    M = np.ones((1, S), bool)
    r = DA.rel4(Cm, T0, np.array([T0]), np.array([0]), M)
    lr = math.log(1.1)
    assert abs(r[0] - 1e4 * (lr - lr / S)) < 1e-9
    M2 = np.zeros((1, S), bool)
    M2[0, :4] = True                                         # 4 basket tokens < MIN_BASKET
    assert np.isnan(DA.rel4(Cm, T0, np.array([T0]), np.array([0]), M2)[0])
    Cm[4, 0] = np.nan                                        # own close missing
    assert np.isnan(DA.rel4(Cm, T0, np.array([T0]), np.array([0]), M)[0])
    assert np.isnan(DA.rel4(Cm, T0, np.array([T0 + 30 * C.MIN]), np.array([1]), M)[0])   # off the hour grid


def test_floor_hour_and_widen():
    assert DA.floor_hour([C.ms(2026, 12, 1, 4, 39)])[0] == C.ms(2026, 12, 1, 4)
    from ai_trader.research.desknum import run as RU
    rel = np.linspace(-2, 2, 1001)
    k = RU.widen_factor(rel, np.full(1001, -1.0), np.full(1001, 1.0))
    assert abs(k - 1.6) < 0.01


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "desk" / "x.json")


def test_later_refuses_early():
    import pytest

    from ai_trader.research.desknum import later as LA

    with pytest.raises(SystemExit):
        LA.read(now_ms=C.ms(2027, 4, 6, 23))
