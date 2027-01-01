"""Offline tests for BTCNQ2 (no data files read)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.btcnq2 import common as C
from ai_trader.research.btcnq2 import data as D
from ai_trader.research.btcnq2 import later as LT
from ai_trader.research.btcnq2 import stats as S


def test_expiry_calendars():
    assert D._third_fridays([2024])[:2] == ["2024-03-15", "2024-06-21"]
    lf = D._last_fridays([2024])
    assert lf[0] == "2024-01-26" and lf[2] == "2024-03-29" and lf[11] == "2024-12-27"


def test_expiry_rows_fall_back_to_previous_row():
    ds = ["2024-03-26", "2024-03-27", "2024-03-28", "2024-04-01"]      # Good Friday 03-29 has no row
    assert D.expiry_rows(C.BTCF, ds) == {2}


def test_zscore_matches_loop():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(200)
    r[[10, 70, 71]] = np.nan
    z, sd = D.zscore(r, 60, 50)
    for i in (60, 61, 100, 199):
        w = r[i - 60:i]
        w = w[np.isfinite(w)]
        if np.isfinite(r[i]):
            assert abs(z[i] - r[i] / np.std(w, ddof=1)) < 1e-10
    assert np.isnan(z[:60]).all() and np.isnan(z[70])


def test_slope_hc_equals_polyfit_and_tb_detects_planted_tail():
    rng = np.random.default_rng(1)
    x = rng.standard_t(4, 4000)
    y = 0.3 * x + 0.4 * (np.abs(x) > 2) * x + rng.standard_normal(4000)
    b, se = S.slope_hc(x, y)
    assert abs(b[0] - np.polyfit(x, y, 1)[0]) < 1e-10 and se[0] > 0
    c = S.one(S.tb(x, y))
    assert c["diff"] > 0.2 and c["t"] > 2


def test_constant_beta_forbes_rigobon():
    rng = np.random.default_rng(2)
    x = rng.standard_t(4, 20000)
    y = 0.3 * x + rng.standard_normal(20000)
    c = S.one(S.tb(x, y))
    ct, cb = S.corr_tb(x, y)
    assert abs(c["diff"]) < 0.05                 # slope contrast unbiased
    assert ct[0] - cb[0] > 0.15                  # correlation contrast inflated


def test_shift_values_whole_weeks():
    od = np.arange(700000, 700070)
    v = np.arange(70, dtype=float)
    m = S.shift_values(od, od, v, [1])
    assert m[0, 7] == 0.0 and m[0, 0] == 63.0    # circular over 70 days (10 weeks)


def test_recall_test_and_rule():
    td = np.repeat(np.array([f"d{i:03d}" for i in range(100)]), 10)
    J = np.zeros(1000, bool)
    J[::10] = True
    A = np.zeros(1000, bool)
    B = J.copy()
    c = S.recall_test(J, A, B, td, 2000, 0)
    assert c["recall_B"] == 1.0 and c["recall_A"] == 0.0 and c["p_up"] < 0.01
    assert S.tag_verdict(c) == "supports"
    c2 = S.recall_test(J, B, A, td, 2000, 0)
    assert S.tag_verdict(c2) == "contradicts"


def test_verdict_rules():
    L = {"IS": {"pass": 1.7, "contra": -1.86}, "period_q05": {p: -1.6 for p in C.PERIODS}}
    tp = {p: 0.5 for p in C.PERIODS}
    npd = {p: 20 for p in C.PERIODS}
    assert S.tb_verdict_is(2.0, tp, L, 100, npd)[0] == "supports"
    assert S.tb_verdict_is(2.0, tp | {"P3": -1.7}, L, 100, npd)[0] == "inconclusive"
    assert S.tb_verdict_is(-2.0, tp, L, 100, npd)[0] == "contradicts"
    assert S.tb_verdict_is(2.0, tp, L, 50, npd)[0] == "inconclusive"


def test_guard_and_later_refuse():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(SystemExit):
        LT.read_tailbeta("2027-06-01")
    with pytest.raises(SystemExit):
        LT.read_tag("2027-01-05")
