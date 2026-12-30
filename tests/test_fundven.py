"""FUNDVEN offline tests (no data files): the month grid, the trailing table's point-in-time window, its fallbacks and
arithmetic, the segment rule on a calibrated world, and the later reads' date guard."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.fundven import common as C


def test_months_grid():
    m = C.months(2025, 11, 2026, 2)
    assert len(m) == 4 and m[0][0] == C.ms(2025, 11, 1) and m[-1][1] == C.ms(2026, 3, 1)
    assert [len(C.SEG[s][1]) for s in C.SEG] == [18, 42, 13, 5, 5]
    assert C.L_MONTHS[0][0] == C.L_ORIGINS[0] and C.L_MONTHS[-1][1] == C.ms(2027, 7, 1)


def _world(ratio_by_month, n_per_day=20, seed=0):
    rng = np.random.default_rng(seed)
    t, sym, side, iv, num, cost = [], [], [], [], [], []
    for (a, b), r in ratio_by_month:
        for d in range(a, b, C.DAY):
            c = rng.uniform(0.5, 1.5, n_per_day)
            t += [d] * n_per_day
            sym += [f"S{k}" for k in rng.integers(0, 40, n_per_day)]
            side += list(rng.choice([-1, 1], n_per_day))
            iv += list(rng.choice([4.0, 8.0], n_per_day))
            cost += list(c)
            num += list(r * c * np.exp(rng.normal(0, 0.3, n_per_day) - 0.045))
    return (np.array(t), np.array(sym), np.array(side, float), np.array(iv), np.array(num), np.array(cost))


def test_table_constant_world_prices_totals():
    ml = C.months(2025, 1, 2025, 12)
    t, sym, side, iv, num, cost = _world([(m, 0.7) for m in ml])
    tab = C.table_rows(t, sym, side, iv, num, cost, ml[3:])
    L = math.log(tab["num"].sum() / tab["den"].sum())
    assert abs(L) < 0.03
    assert np.allclose(tab["ratio"], 0.7, atol=0.05)
    r = C.seg_test(tab, seed=1, B=300)
    assert r["part"]["pass"] and not r["part"]["contra"]


def test_table_window_is_point_in_time():
    ml = C.months(2025, 1, 2025, 6)
    t, sym, side, iv, num, cost = _world([(m, 0.5 if i < 3 else 5.0) for i, m in enumerate(ml)])
    # April's table sees only January .. March (ratio 0.5), never April's own rows (ratio 5)
    tab = C.table_rows(t, sym, side, iv, num, cost, [ml[3]])
    assert np.allclose(tab["ratio"], 0.5, atol=0.05)
    # a 7-day lag leaves the last week of March out of April's table
    tab7 = C.table_rows(t, sym, side, iv, num, cost, [ml[3]], lag_ms=7 * C.DAY)
    assert tab7["counts"]["rows"] == tab["counts"]["rows"]


def test_table_fallbacks_and_drops():
    ml = C.months(2025, 1, 2025, 2)
    t = np.array([ml[0][0] + k * C.DAY for k in range(31)] + [ml[1][0]])
    n = len(t)
    side = np.array([1.0] * n)
    iv = np.array([8.0] * 31 + [4.0])           # the test row's cell (4 h, +) has no training rows -> side cell
    num = np.ones(n)
    cost = np.full(n, 2.0)
    tab = C.table_rows(t, np.array(["A"] * n), side, iv, num, cost, [ml[1]])
    assert tab["counts"]["level"]["side"] == 1 and tab["ratio"][0] == pytest.approx(0.5)
    tab2 = C.table_rows(t[-1:], np.array(["A"]), side[-1:], iv[-1:], num[-1:], cost[-1:], [ml[1]])
    assert tab2["counts"]["dropped_no_table"] == 1 and tab2["counts"]["rows"] == 0


def test_std_verdict_and_holm():
    assert C.std_verdict(True, False, True, False)[2] == "supports"
    assert C.std_verdict(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert C.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}


def test_later_refuses_before_read_date():
    from ai_trader.research.fundven import later as L

    for w in ("tab", "8h", "7d", "bn"):
        with pytest.raises(SystemExit):
            L.read(w, now_ms=C.ms(2027, 6, 30))
