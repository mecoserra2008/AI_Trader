"""Offline tests for FRAGIL's pure pieces (no data files)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.fragil import common as C
from ai_trader.research.fragil import data as D
from ai_trader.research.fragil import models as M


def test_basket_eligibility_and_min():
    nh = 24 * 40
    R = np.full((nh, 7), 0.01)
    syms = ["A", "B", "BTCUSDT", "C", "D", "E", "F"]
    first = {s: C.GRID0 for s in syms}
    first["F"] = C.GRID0 + 20 * C.DAY                       # eligible only from day 50 -> never here
    rb, n = D.basket(R, syms, first)
    assert n[0] == 0 and rb[0] == 0.0                      # nobody eligible before 30 days
    h = 31 * 24
    assert n[h] == 5 and abs(rb[h] - 0.01) < 1e-12         # BTC excluded, F not yet eligible


def test_har_rows_windows():
    nh = 24 * 60
    rb = np.zeros(nh)
    rb[24 * 40] = -0.1                                     # one negative hour: bar opening at hour 960
    nb = np.full(nh, 10)
    t = np.array([C.GRID0 + 24 * 40 * C.H1, C.GRID0 + (24 * 40 + 1) * C.H1])
    P = D.har_rows(rb, nb, t)
    assert abs(P["rs_next"][0] - 0.01) < 1e-15             # target includes the bar opening at t
    assert P["rs_next"][1] == 0.0                          # and not after it passes
    assert abs(np.exp(P["rsn_d"][1]) - 0.01) < 1e-12       # trailing 24 h holds it at the next stamp
    assert np.exp(P["rsn_d"][0]) <= 2e-10                  # not at t itself (bar not closed)


def test_daily_matrix_alignment():
    day0 = C.GRID0
    ts = day0 + np.arange(0, 24 * 5) * C.H1
    c = np.exp(np.arange(len(ts)) * 0.001)
    R, _ = D.daily_matrix({"X": (ts, c)}, day0, 5)
    assert np.isnan(R[0, 0])                               # day 0 has no start close
    assert abs(R[1, 0] - 24 * 0.001) < 1e-12


def test_ar_stats_perfect_corr():
    rng = np.random.default_rng(0)
    f = rng.standard_normal(60)
    W = np.column_stack([f + 1e-9 * rng.standard_normal(60) for _ in range(10)])
    s = D.ar_stats(W)
    assert s["ar1"] > 0.999 and s["nclus"] == 1.0
    W2 = rng.standard_normal((60, 10))
    assert D.ar_stats(W2)["ar1"] < 0.5


def test_walk_fwl_equals_direct_ols():
    rng = np.random.default_rng(1)
    n = 900
    t = C.TRAIN_FROM + np.arange(n) * C.H8
    Xh = np.column_stack([np.ones(n), rng.standard_normal((n, 4))])
    x = rng.standard_normal(n)
    y = Xh @ np.array([0.1, 0.5, 0.2, 0.1, 0.0]) + 0.3 * x + rng.standard_normal(n)
    oos = C.TRAIN_FROM + 200 * C.DAY
    w = M.walk(t, y, Xh, x[:, None], oos_from=oos)
    org = w["origins"]
    O, O2 = org[0], org[1]
    tr = (t >= C.TRAIN_FROM) & (t + 72 * C.H1 <= O)
    te = (t >= O) & (t < O2)
    A = np.column_stack([Xh, x])
    b = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
    e = y[tr] - A[tr] @ b
    assert np.allclose(w["ya"][te, 0], A[te] @ b)
    assert np.allclose(w["sa"][te, 0], e @ e / (tr.sum() - 6))


def test_nw_matches_macropc():
    from ai_trader.research.macropc import models as MM

    d = np.random.default_rng(2).standard_normal(500)
    m1, t1 = MM.nw_t(d, 24)
    m2, t2 = M.nw_t_mat(d[:, None], 24)
    assert abs(m1 - m2[0]) < 1e-12 and abs(t1 - t2[0]) < 1e-9


def test_breadth_and_eq_pairs():
    P = np.array([[0.95, 0.5, np.nan, 0.9, 0.1, 0.2, 0.3, 0.4, 0.99], [np.nan] * 9])
    b = D.breadth(P)
    assert abs(b[0] - 3 / 8) < 1e-12 and np.isnan(b[1])
    assert abs(D.breadth(P, hi=None, lo=0.10)[0] - 1 / 8) < 1e-12
    Dm = np.arange(12.0).reshape(3, 4)
    E = M.eq_pairs(Dm)
    assert E.shape == (3, 2) and np.all(E == -1.0)


def test_guard_refuses_lake():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "other" / "x.json")


def test_month_starts_and_era():
    o = M.month_starts(C.ms(2021, 10, 1), C.ms(2022, 1, 2))
    assert [C.iso(x)[:10] for x in o] == ["2021-10-01", "2021-11-01", "2021-12-01", "2022-01-01"]
    assert C.era_of(C.ms(2024, 7, 1)) == "E3" and C.era_of(C.ms(2026, 7, 2)) == "HO"
