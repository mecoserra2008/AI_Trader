"""XVB engine tests (synthetic): fills, worst-case ordering, gap-through, EOD exit, one-per-day, ATR causality."""

from datetime import date, timedelta

import numpy as np

from ai_trader.research.xvb import data as X
from ai_trader.research.xvb import engine as E


def _tier(O, H, L, C, atr=0.02, cost=None):
    O, H, L, C = (np.atleast_2d(np.asarray(a, float)) for a in (O, H, L, C))
    D, B = O.shape
    dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(D)]
    a = np.full(D, atr)
    return {"name": "T", "dates": dates, "O": O, "H": H, "L": L, "C": C, "V": np.ones_like(C), "bar_min": np.arange(B),
            "bar_len": 1, "cut": B, "first2h": B, "atr": {5: a, 14: a, 20: a}, "prev_close": np.full(D, 100.0),
            "prev_open": np.full(D, 100.0), "vix_open": np.full(D, 20.0), "vix_med": np.full(D, 18.0),
            "atr_hi": np.ones(D, bool), "cost": cost or {"type": "bps", "fee": 0.0, "half": 0.0, "slip": 0.0, "how_half": None},
            "ann": 252, "kind": "us", "seg": np.array(["IS"] * D)}


def test_long_breakout_to_close():
    # open 100, ATR 2 % -> U = 101, stop = 101 - 0.4 = 100.6; rises to 103 close
    t = _tier([[100, 100.5, 101.5, 102]], [[100.4, 101.2, 102.5, 103]], [[99.9, 100.7, 101.2, 101.8]], [[100.3, 101.1, 102, 103]])
    r = E.simulate(t, E.DEFAULT, need_trades=True)
    assert r["n"][0] == 1
    exp = np.log(103 / 101) / (0.2 * 0.02)
    assert abs(r["R"][0] - exp) < 1e-9


def test_worst_case_same_bar_stop():
    # bar 1 spans the level 101 and the stop 100.6 -> stopped in the same bar (worst case)
    t = _tier([[100, 100.8, 102]], [[100.5, 101.3, 103]], [[99.9, 100.5, 101.5]], [[100.6, 101.0, 102.8]])
    r = E.simulate(t, E.DEFAULT, need_trades=True)
    tr = r["trades"]
    assert tr.shape[0] == 1 and tr[0, 4] == 1
    assert abs(r["R"][0] - np.log(100.6 / 101) / 0.004) < 1e-9


def test_ohlc_path_heuristic_avoids_up_bar_stop():
    # same bar but close >= open (O-L-H-C): the low came before the high -> not stopped under the heuristic
    t = _tier([[100, 100.8, 102]], [[100.5, 101.3, 103]], [[99.9, 100.5, 101.5]], [[100.6, 101.0, 102.8]])
    r = E.simulate(t, E.V("o", order="ohlc"), need_trades=True)
    assert r["trades"][0, 4] == 0
    assert abs(r["R"][0] - np.log(102.8 / 101) / 0.004) < 1e-9


def test_gap_through_fills_at_open():
    # bar 1 opens at 101.5 above U = 101 -> fill at 101.5
    t = _tier([[100, 101.5]], [[100.5, 102]], [[99.9, 101.4]], [[100.4, 101.9]])
    r = E.simulate(t, E.DEFAULT, need_trades=True)
    assert abs(r["R"][0] - np.log(101.9 / 101.5) / 0.004) < 1e-9


def test_both_sides_and_one_per_day():
    # long triggers and is stopped, then short triggers and runs to the close
    O = [[100, 100.9, 100.6, 99.3]]
    H = [[100.3, 101.1, 100.7, 99.35]]
    L = [[99.8, 100.9, 100.5, 98.0]]
    C = [[100.2, 101.0, 100.55, 98.2]]
    t = _tier(O, H, L, C)
    r = E.simulate(t, E.DEFAULT, need_trades=True)
    assert r["n"][0] == 2
    r1 = E.simulate(t, E.V("one", one=True))
    assert r1["n"][0] == 1


def test_eod_only_unit_is_one_atr():
    t = _tier([[100, 100.5, 101.5]], [[100.4, 101.2, 102.5]], [[99.9, 100.7, 101.2]], [[100.3, 101.1, 102]])
    r = E.simulate(t, E.V("eod", s=None))
    assert abs(r["R"][0] - np.log(102 / 101) / 0.02) < 1e-9


def test_costs_reduce_R():
    c = {"type": "bps", "fee": 5e-4, "half": 1e-4, "slip": 2e-4, "how_half": None}
    t0 = _tier([[100, 100.5, 101.5]], [[100.4, 101.2, 102.5]], [[99.9, 100.7, 101.2]], [[100.3, 101.1, 102]])
    t1 = _tier([[100, 100.5, 101.5]], [[100.4, 101.2, 102.5]], [[99.9, 100.7, 101.2]], [[100.3, 101.1, 102]], cost=c)
    d = E.simulate(t0, E.DEFAULT)["R"][0] - E.simulate(t1, E.DEFAULT)["R"][0]
    assert abs(d - (5e-4 + 1e-4 + 2e-4 + 5e-4 + 1e-4) / 0.004) < 1e-9


def test_atr_table_uses_prior_day_only():
    day = [date(2024, 1, 1) + timedelta(days=i) for i in range(30)]
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(size=30))
    h, l, o = c + 1, c - 1, c
    tab = X.atr_table(day, o, h, l, c)
    a = X.wilder_atr(h, l, c, 14) / c
    assert abs(tab[14][day[20]] - a[19]) < 1e-12
    h2 = h.copy()
    h2[20] += 50                                   # a shock ON day 20 must not change the value used on day 20
    tab2 = X.atr_table(day, o, h2, l, c)
    assert tab2[14][day[20]] == tab[14][day[20]]


def test_zab_flat_day_no_trade():
    D, B = 20, 60
    O = np.full((D, B), 100.0)
    t = _tier(O, O + 0.01, O - 0.01, O)
    t["bar_len"] = 1
    t["cut"] = B
    assert np.all(E.zab(t) == 0)
