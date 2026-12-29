"""MARKSTOP offline tests (synthetic data only; no lake, archive or markk reads)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.markstop import common as C
from ai_trader.research.markstop import mae as MA
from ai_trader.research.markstop import record as RD
from ai_trader.research.markstop import rpi as RP
from ai_trader.research.markstop import units as U


def test_first_cross_long_short_and_none():
    lo = np.array([10, 9, 8, 7, 9, 10], float)
    hi = lo + 1
    tmin, tmax = C.tables(lo, hi, 3)
    j = C.first_cross(tmin, tmax, np.array([0, 1, 0, 4, 0]), np.array([8.0, 10.5, 6.0, 9.5, 11.5]), np.array([1, -1, 1, 1, -1]), 6)
    assert j.tolist() == [2, 5, -1, 4, -1]


def test_first_cross_nan_never_crosses():
    lo = np.array([np.nan, np.nan, 5.0])
    tmin, tmax = C.tables(lo, lo, 2)
    assert C.first_cross(tmin, tmax, np.array([0]), np.array([6.0]), np.array([1]), 3).tolist() == [2]


def test_ffill_and_leading_nan():
    a = C.ffill(np.array([np.nan, 1.0, np.nan, 3.0, np.nan]))
    assert math.isnan(a[0]) and a[1:].tolist() == [1.0, 1.0, 3.0, 3.0]


def test_minute_last_rollup(monkeypatch):
    monkeypatch.setattr(C, "N3", 40)
    la = {"l": np.r_[np.full(20, 5.0), np.full(20, np.nan)], "h": np.r_[np.full(20, 6.0), np.full(20, np.nan)],
          "c": np.arange(40, dtype=float)}
    la["l"][3] = 4.0
    m = C.minute_last(la)
    assert m["low"][0] == 4.0 and math.isnan(m["low"][1]) and m["close"].tolist() == [19.0, 39.0] and m["first"].tolist() == [0.0, 20.0]


def test_mean_test_direction_and_floor():
    t = np.arange(300) * C.H1
    r = C.mean_test(np.full(300, 1.0) + np.random.default_rng(0).normal(0, 0.01, 300), t, 0.0, "gt")
    assert r["p_reg"] == pytest.approx(1 / 2001) and r["p_opp"] > 0.99
    r2 = C.mean_test(np.full(300, -1.0), t, 0.0, "lt")
    assert r2["p_reg"] == pytest.approx(1 / 2001)
    assert C.mean_test(np.ones(10), t[:10], 0.0, "gt")["data_short"]


def test_ratio_test_inf_and_short():
    d = np.arange(100) % 10
    r = RP.ratio_test(np.ones(100, bool), d, np.zeros(100, bool), d)
    assert r["ratio"] == math.inf and r["p_reg"] < 0.01
    assert RP.ratio_test(np.ones(5, bool), d[:5], np.ones(5, bool), d[:5])["data_short"]
    rd = np.random.default_rng(3).integers(0, 10, 100)
    z = RP.ratio_test(np.r_[np.ones(20), np.zeros(80)].astype(bool), rd, np.r_[np.ones(10), np.zeros(90)].astype(bool), d, thr=2.0)
    assert z["ratio"] == pytest.approx(2.0) and z["z"] == pytest.approx(0.0, abs=1e-9)


def test_us_cash_hours():
    def t(y, m, d, h, mi):
        return C.ms(C.utc(y, m, d, h, mi))
    c = U.us_cash(np.array([t(2026, 12, 1, 14, 29), t(2026, 12, 1, 14, 30), t(2026, 12, 1, 20, 59), t(2026, 12, 1, 21, 0),
                            t(2026, 12, 5, 15, 0), t(2026, 11, 26, 15, 0), t(2026, 11, 27, 17, 59), t(2026, 11, 27, 18, 0)]))
    assert c.tolist() == [False, True, True, False, False, False, True, False]


def test_two_seg():
    assert C.two_seg(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_seg(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_seg(True, False, False, True) == ("supports", "contradicts", "contradicts")


def test_median_test():
    t = np.arange(100) * C.H1 * 6
    r = MA.median_test(np.full(100, 0.5), t)
    assert r["median"] == 0.5 and r["p_reg"] == pytest.approx(1 / 2001)
    assert MA.median_test(np.ones(3), t[:3])["data_short"]


def _seg(p, opp=0.9, short=False, **kw):
    return {"p_reg": p, "p_opp": opp, "p_analytic": p, "data_short": short, **kw}


def test_decide_rules():
    good = _seg(0.001)
    R = {"trig": {g: {"A": good, "B": good} for g in RD.GEOMS},
         "lag": {"A": good, "B": good},
         "wick": {"crypto": {"A": _seg(0.001, p_last_only=0.7), "B": _seg(0.001, p_last_only=0.55)}},
         "rpi": {"A": _seg(None, short=True), "B": good},
         "tf": {"A": _seg(0.5, opp=0.01), "B": good}}
    D = RD.decide(R)
    assert D["primary"]["overall"] == "supports"
    sv = D["secondary"]["verdicts"]
    assert sv["MEC-MARKLAG"]["overall"] == "supports"
    assert sv["REP-WICK-1M"] == {"A": "supports", "B": "inconclusive", "overall": "inconclusive"}
    assert sv["MEC-RPI-TRIG"]["overall"] == "inconclusive"
    assert sv["MEC-MARKTRADFI"]["A"] == "contradicts"
    R["trig"]["4s4h"] = {"A": _seg(0.5), "B": _seg(0.5)}
    assert RD.decide(R)["primary"]["overall"] == "inconclusive"


def test_guard_refuses_outside(tmp_path):
    with pytest.raises(RuntimeError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(RuntimeError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
