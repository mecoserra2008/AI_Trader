"""D2FINE offline tests (synthetic data only; no lake, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.d2fine import common as C
from ai_trader.research.d2fine import data as DA
from ai_trader.research.d2fine import later as L
from ai_trader.research.d2fine import stats as ST


def test_window_values_rv_and_r2():
    rng = np.random.default_rng(0)
    t = np.arange(0, 100, dtype=np.int64) * 5 * C.MIN
    o = np.full(100, 50.0)
    c = o * np.exp(rng.normal(0, 0.002, 100))
    v = DA.window_values(t, o, c, np.array([0, 10 * 5 * C.MIN], np.int64), 90, 120)
    r = np.log(c[18:24] / o[18:24])
    assert v["RV"][0] == pytest.approx(np.sum(r ** 2), abs=1e-15)
    assert v["R2"][0] == pytest.approx(np.log(c[23] / o[18]) ** 2, abs=1e-15)
    assert v["n"].tolist() == [6, 6]


def test_window_invalid_when_a_bar_is_missing():
    t = np.delete(np.arange(0, 40, dtype=np.int64) * 5 * C.MIN, 13)
    o = np.full(len(t), 10.0)
    v = DA.window_values(t, o, o * 1.001, np.array([0], np.int64), 60, 90)
    assert np.isnan(v["RV"][0]) and np.isnan(v["R2"][0]) and v["n"][0] == 5


def test_rollup_5m_requires_five_rows():
    t = np.arange(0, 15, dtype=np.int64) * C.MIN
    o = np.arange(1, 16, dtype=float)
    tt, oo, cc = DA.rollup_5m(t, o, o + 0.25)
    assert tt.tolist() == [0, 5 * C.MIN, 10 * C.MIN] and oo.tolist() == [1.0, 6.0, 11.0] and cc.tolist() == [5.25, 10.25, 15.25]
    tt, _, _ = DA.rollup_5m(np.delete(t, 3), np.delete(o, 3), np.delete(o, 3))
    assert tt.tolist() == [5 * C.MIN, 10 * C.MIN]


def test_decide_rule():
    rng = np.random.default_rng(1)
    ra, rb = rng.normal(1.2, 0.1, 3000), rng.normal(1.5, 0.15, 3000)
    assert ST.decide(1.8, 0.9, ra, rb)["verdict"] == "supports"
    assert ST.decide(1.25, 0.9, ra, rb)["verdict"] == "inconclusive"     # A not clear of 1.2
    assert ST.decide(1.8, 1.4, ra, rb)["verdict"] == "inconclusive"      # B not clear of 1.5
    assert ST.decide(1.8, 2.2, ra, rb)["verdict"] == "contradicts"
    assert ST.decide(None, 1.0, ra, rb)["verdict"] == "inconclusive"


def test_p_high_low():
    ref = np.arange(1, 100, dtype=float)
    assert ST.p_high(99.5, ref) == pytest.approx(1 / 100)
    assert ST.p_low(0.5, ref) == pytest.approx(1 / 100)
    assert ST.p_high(None, ref) is None


def test_boot_uses_same_resamples():
    rng = np.random.default_rng(2)
    pm = {"N": rng.chisquare(3, 30) * 1.5, "D": rng.chisquare(3, 30)}
    b = ST.boot(pm, pm, np.ones(30, bool), 300, 5)
    assert b["lb90_a"] == b["lb90_b"] and b["ub90_a"] == b["ub90_b"] and b["meetings"] == 30


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_eras_and_pins():
    assert C.era_of(C.ms(2020, 6, 10, 18)) == "E1"
    assert C.era_of(C.ms(2023, 2, 1, 19)) == "E2"
    assert C.era_of(C.ms(2026, 9, 16, 18)) == "HO"
    assert C.era_of(C.ms(2026, 10, 28, 18)) is None
    p = L.pins()
    assert set(p) == set(L.PIN_FILES) and all(len(v) == 16 for v in p.values())


def test_later_refuses_early():
    from datetime import UTC, datetime

    with pytest.raises(SystemExit):
        L.read(now=datetime(2027, 6, 1, tzinfo=UTC))
