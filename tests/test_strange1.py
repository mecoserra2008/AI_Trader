"""STRANGE1 offline tests: point-in-time conditioners, window returns, calendar rules and the family statistics."""

from __future__ import annotations

from datetime import date

import numpy as np

from ai_trader.research.strange1 import common as K
from ai_trader.research.strange1.fs import event_frame, trailing_flags

H, DAY, M = K.H, K.DAY, K.M


def _grid(n_min: int = 3 * 1440, seed: int = 1) -> K.Grid:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n_min)))
    o = np.r_[100.0, c[:-1]]
    qv = np.full(n_min, 10.0, np.float32)
    bq = np.full(n_min, 6.0, np.float32)
    return K.Grid(0, {"O": o, "C": c, "QV": qv, "BQ": bq})


def test_grid_window_return_and_imbalance():
    g = _grid()
    a, b = np.array([60 * M]), np.array([120 * M])
    r = g.ret(a, b)[0]
    assert np.isclose(r, np.log(g.A["C"][119] / g.A["O"][60]))
    assert np.isclose(g.imbalance(a, b)[0], (2 * 6 - 10) / 10)       # 60 % taker buys -> +0.2
    # sigma at t uses only hours ending at or before t
    s1 = g.sigma1h(np.array([48 * H]), hours=24, min_n=10)[0]
    g.A["C"][48 * 60:] *= 5.0                                         # a later shock must not change the earlier sigma
    g2 = K.Grid(0, g.A)
    assert np.isclose(g2.sigma1h(np.array([48 * H]), hours=24, min_n=10)[0], s1)


def test_trailing_flags_strictly_past_and_strict_gt():
    ts = np.arange(200) * 8 * H
    f = np.full(200, 1e-4)
    f[150] = 5e-4
    hi, q = trailing_flags(ts, f)
    assert not hi[:150].any()                 # default-rate events are not HIGH when p80 sits at the default
    assert hi[150]
    assert not np.isfinite(q[:100]).all()     # warm-up NaN (45 days, 50 values)
    f2 = f.copy()
    f2[160:] = 1.0                            # future values never change past flags
    hi2, q2 = trailing_flags(ts, f2)
    assert (hi2[:151] == hi[:151]).all() and np.allclose(np.nan_to_num(q2[:151]), np.nan_to_num(q[:151]))


def test_event_frame_uses_previous_rate_for_pre_windows():
    ts = np.arange(300) * 8 * H
    rate = np.where(np.arange(300) % 2 == 0, 1e-4, -2e-4)
    E = event_frame(ts, rate.copy(), rate, np.full(300, 8))
    k = 200
    assert E["f_prev"][k] == rate[k - 1] and E["f_T"][k] == rate[k]
    assert E["d_prev"][k] == np.sign(rate[k - 1])


def test_cme_last_trading_day_rules():
    assert K.cme_last_trading_day(2024, 3) == date(2024, 3, 28)      # Good Friday 2024-03-29 -> Thursday
    assert K.cme_last_trading_day(2026, 12) == date(2026, 12, 24)    # Dec 25 is the last Friday
    assert K.cme_last_trading_day(2025, 1) == date(2025, 1, 31)
    assert K.last_friday(2026, 6) == date(2026, 6, 26)


def test_dk_slope_recovers_slope():
    rng = np.random.default_rng(3)
    t = np.repeat(np.arange(500), 5)
    x = rng.uniform(0, 1, len(t))
    y = 0.5 * x + rng.normal(0, 1, len(t))
    r = K.dk_slope(t, x, y, 3)
    assert abs(r["beta"] - 0.5) < 0.2 and r["t"] > 3


def test_bh_and_romano_wolf():
    q = K.bh(np.array([0.001, 0.02, 0.5, 0.9]))
    assert np.allclose(q, [0.004, 0.04, 0.6666667, 0.9], atol=1e-6)
    rng = np.random.default_rng(5)
    nd = 400
    cells = {}
    for name, mu in (("a", 0.5), ("b", 0.0), ("c", 0.0)):
        x = rng.normal(mu, 1, nd)
        cells[name] = {"A": x, "Bd": np.ones(nd), "Cn": None, "Dd": None}
    rw = K.romano_wolf(cells, {"a": 1.0, "b": 1.0, "c": 1.0}, B=300, block=5.0)
    assert rw["a"]["p_rw"] < 0.01 and rw["b"]["p_rw"] > 0.05
    assert rw["a"]["p_rw"] <= rw["b"]["p_rw"] or rw["a"]["p_rw"] <= rw["c"]["p_rw"]


def test_welch_and_nw():
    rng = np.random.default_rng(7)
    w = K.welch(rng.normal(1, 1, 200), rng.normal(0, 1, 300), 1, 4)
    assert w["t"] > 5
    assert np.isnan(K.nw_mean(np.array([1.0, 2.0]), 1)["t"])
