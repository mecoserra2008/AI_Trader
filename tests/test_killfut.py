"""Offline tests for KILLFUT (src/ai_trader/research/killfut/): frozen later-read pieces, rule engines, calibration, guards."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.killfut import common as C
from ai_trader.research.killfut import costop as CO
from ai_trader.research.killfut import ddmeth as DM
from ai_trader.research.killfut import fut as F
from ai_trader.research.killfut import stopcap as SC


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    assert C.guard(C.OUT / "x.json").parent == C.OUT.resolve()


def test_frozen_pins_unchanged():
    got = SC.pins()
    assert set(got) == set(SC.PINS)
    assert all(got[k] == v for k, v in SC.PINS.items())


def test_verdict_cases():
    s = {"cap": 4.3, "truth_q90": 4.35}
    assert SC.verdict(s, {"q05": 4.10, "q95": 4.50}) == "supports"
    assert SC.verdict(s, {"q05": 3.80, "q95": 4.90}) == "inconclusive"
    assert SC.verdict({"cap": 4.3, "truth_q90": 5.0}, {"q05": 4.60, "q95": 5.40}) == "contradicts"
    assert SC.verdict({"cap": 4.3, "truth_q90": 3.6}, {"q05": 3.20, "q95": 4.00}) == "contradicts"
    assert SC.verdict({"cap": None, "truth_q90": 4.0}, {"q05": 3.9, "q95": 4.1}) == "inconclusive"
    assert SC.verdict(s, {"q05": 3.9, "q95": 4.75}, SC.BAND, SC.ARM_SUP_BAND) == "supports"


def test_week_index_window():
    wk, nw = SC.week_index(np.array([SC.WIN[0], SC.WIN[0] + 7 * C.DAY_MS, SC.WIN[1] - 1]), SC.WIN)
    assert nw == 25 and list(wk) == [0, 1, 24]


def _truth(n=60, seed=1):
    rng = np.random.default_rng(seed)
    e = SC.WIN[0] + rng.integers(0, SC.WIN[1] - SC.WIN[0], n)
    return pl.DataFrame({"entry_ms": e.astype(np.int64), "net_r6": np.ones(n), "mae6_sigma": rng.lognormal(0.5, 0.6, n), "symbol": ["X"] * n})


def test_boot_truth_deterministic_and_brackets():
    t = _truth()
    a, b = SC.boot_truth(t, SC.WIN, b=300), SC.boot_truth(t, SC.WIN, b=300)
    assert a == b
    q = float(np.quantile(t["mae6_sigma"].to_numpy(), 0.9))
    assert a["q05"] < q < a["q95"] and a["weeks"] == 25


def test_statistic_window_filter():
    t = _truth().vstack(pl.DataFrame({"entry_ms": [SC.WIN[1] + 1], "net_r6": [1.0], "mae6_sigma": [99.0], "symbol": ["X"]}))
    path = [{"monday_ms": SC.READ_MONDAY, "cap": 4.0, "n_winners": 30}]
    s = SC.statistic(path, t, SC.READ_MONDAY, SC.WIN)
    assert s["truth_n"] == 60 and s["truth_q90"] < 99 and math.isclose(s["gap"], s["truth_q90"] - 4.0)
    assert SC.statistic(path, t, SC.READ_MONDAY + 1, SC.WIN)["cap"] is None


def test_read_refuses_early():
    from datetime import UTC, datetime

    with pytest.raises(SystemExit):
        SC._gate(datetime(2027, 7, 5, tzinfo=UTC), False)


def test_first_idx_and_roll():
    m = np.array([[False, True, True], [False, False, False]])
    assert list(F.first_idx(m)) == [2, 0]
    y = np.array([[1.0] * 5 + [-10.0] + [1.0] * 4])
    assert F.roll_first(y, 3, 1)[0] == 6
    assert F.roll_first(y, 3, 4)[0] == 7


def test_maxdd_running():
    r = np.array([[0.1, -0.5, 0.2, 0.0]])
    dd = F.maxdd_running(r)
    assert np.all(np.diff(dd, axis=1) >= 0) and math.isclose(dd[0, -1], 0.5)


def test_calibration_hits_alpha_on_iid():
    rng = np.random.default_rng(3)
    z = rng.standard_normal(4000)
    z = (z - z.mean()) / z.std(ddof=1)
    cal = F.calibrate(z, 252.0, 0.5, -0.3, 252, [126, 252, 378], seed=11, n_paths=2000)
    assert cal["h"] > 0 and cal["c"] > 0 and cal["b"] > 0
    f = F.evaluate(z, 0.01, 252.0, 0.5, 252, cal, [126, 252, 378], 63, 21, {}, None, seed=11, n_paths=2000)
    for k in ("CUSUM", "SPRT"):
        assert abs(np.mean((f[k] > 0) & (f[k] <= 252)) - 0.10) < 0.01
    assert abs(np.mean(f["GS"] > 0) - 0.10) < 0.02


def test_gs_b_monotone():
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((5000, 4)).cumsum(axis=1) / np.sqrt(np.arange(1, 5))
    b = F.gs_b(Z, 4)
    assert 1.3 < b < 1.6                       # normal-theory O'Brien-Fleming constant for 4 looks at 10 %


def test_ddmeth_calibration_slope_uniform():
    import pandas as pd

    rng = np.random.default_rng(7)
    P = pd.DataFrame({"pit_X": rng.random(20000)})
    c = DM._calib(P, "X")
    assert abs(c["slope"] - 1) < 0.05 and abs(c["intercept"]) < 0.02


def test_costop_fr_formula_and_ratio():
    df = pl.DataFrame({"origin": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], "btc_beta": [True, False] * 6, "unknown": [False] * 12,
                       "stress_corr": [0.9, 0.8] * 6, "co_stops": [10, 5] * 6, "btc_down_hours": [20, 20] * 6})
    d2 = CO.with_fr(df, {o: 1.0 for o in range(1, 7)})
    assert math.isclose(d2["rho_fr"][1], 0.8 / math.sqrt(1 + 1.0 * (1 - 0.64)))
    r = CO.ratio_boot(df, 0, 10, seed=1)
    assert math.isclose(r["ratio"], 0.5) and math.isclose(r["ratio_q05"], 0.5)
