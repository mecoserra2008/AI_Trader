"""ALTD2 offline tests (synthetic data only; no data files, no lake, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.altd2 import common as C
from ai_trader.research.altd2 import data as DA
from ai_trader.research.altd2 import stats as ST


def _day(n=200, seed=0):
    rng = np.random.default_rng(seed)
    T = np.array([C.ms(2025, 3, 5, 19)], np.int64)
    ts = T[0] + np.arange(0, n, dtype=np.int64) * C.MIN
    o = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    c = o * np.exp(rng.normal(0, 1e-3, n))
    return T, ts, o, c


def test_bar_returns_and_coverage():
    T, ts, o, c = _day()
    v = DA.day_values(ts, o, c, T, ts)
    assert v["R"][0, 0] == pytest.approx(np.log(c[34] / o[30]), abs=1e-6)
    assert v["R"][0, 12] == pytest.approx(np.log(c[94] / o[90]), abs=1e-6)
    assert v["cov"][0] == 120 and v["cov_raw"][0] == 120


def test_missing_minute_invalidates_only_its_bar():
    T, ts, o, c = _day()
    keep = np.ones(len(ts), bool)
    keep[92] = False
    v = DA.day_values(ts[keep], o[keep], c[keep], T, ts)
    assert np.isnan(v["R"][0, 12]) and np.isfinite(v["R"][0, 11]) and np.isfinite(v["R"][0, 13])
    assert v["cov"][0] == 119 and v["cov_raw"][0] == 120
    bars = v["R"].astype(float)
    assert np.isnan(DA.window_rv(bars, "B")[0]) and np.isfinite(DA.window_rv(bars, "A")[0])


def test_nonpositive_price_is_invalid():
    T, ts, o, c = _day()
    o = o.copy()
    o[60] = 0.0
    v = DA.day_values(ts, o, c, T, ts)
    assert np.isnan(v["R"][0, 6])


def test_basket_mean_warmup_and_half_rule():
    R = np.full((3, 2, C.NBARS), np.nan, np.float32)
    R[0] = 0.01
    R[1] = 0.03
    R[2, 0] = 0.05
    W = np.array([[True, True], [True, True], [False, True]])
    bb = DA.basket_bars(R, [0, 1, 2], W)
    assert bb[0, 0] == pytest.approx(0.02) and bb[1, 0] == pytest.approx(0.02)
    R[1, 0, 3] = np.nan
    bb2 = DA.basket_bars(R, [0, 1, 2], W)
    assert np.isnan(bb2[0, 3]) and np.isfinite(bb2[1, 3])
    assert DA.window_rv(bb, "B")[0] == pytest.approx(6 * 0.02 ** 2)


def test_members_rule():
    K = {"syms": ["BTCUSDT", "AAAUSDT", "BBBUSDT", "ETHUSDT"], "cov": np.array([[120, 120, 120, 120], [120, 118, 117, 120], [120, 120, 120, 120],
                                                                           [120, 120, 120, 120]], np.int16)}
    K["cov_raw"] = K["cov"]
    m = DA.members(K, {"E1": [0, 1, 2, 3]}, 0.75)
    assert m["E1"] == [1, 2]
    assert DA.members(K, {"E1": [0, 1, 2, 3]}, 1.0)["E1"] == [2]


def test_mask_rows():
    X = np.array([[1.0, np.nan], [2.0, 3.0]])
    Y = DA.mask_rows(X, np.array([True, False]))
    assert Y[0, 0] == -1.0 and np.isnan(Y[0, 1]) and Y[1, 1] == 3.0 and X[0, 0] == 1.0


def test_decide_outcomes():
    rng = np.random.default_rng(3)
    ref = rng.normal(1.2, 0.1, 2000)
    eref = {e: rng.normal(1.2, 0.3, 2000) for e in C.IS_ERAS}
    assert ST.decide(1.6, ref, {"E1": 1.5, "E2": 1.4, "E3": 1.6}, eref, 44)["verdict"] == "supports"
    assert ST.decide(1.6, ref, {"E1": 0.4, "E2": 1.4, "E3": 1.6}, eref, 44)["verdict"] == "inconclusive"
    assert ST.decide(0.9, ref, None, None, 44)["verdict"] == "contradicts"
    assert ST.decide(1.22, ref, None, None, 44)["verdict"] == "inconclusive"
    assert ST.decide(2.0, ref, None, None, 12)["verdict"] == "inconclusive"


def test_segment_columns_and_eras():
    an = [(C.ms(2022, 6, 15, 18), "2022-06-15", []), (C.ms(2023, 3, 22, 18), "2023-03-22", []), (C.ms(2026, 12, 9, 19), "2026-12-09", [])]
    assert ST.seg_col_ok(an).tolist() == [[True, False, False, False], [False, True, False, False], [False, False, False, True]]
    f = ST.members_ok({"E1": [5], "E2": [7], "HO": [5, 7]}, [5, 7])
    assert f(an).tolist() == [[True, False], [False, True], [True, True]]


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
