"""ROBTIME offline tests (synthetic; no data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.robtime import common as C


def _weeks(n=3 * 52 * 2 + 10, start="2005-01-03"):
    return pd.date_range(start, periods=n, freq="W-MON")


def test_week_rows_never_straddle_block_edge():
    m = pd.DatetimeIndex(["2007-12-24", "2007-12-31", "2008-01-07"])
    r = C.week_rows(m, pd.Timestamp("2005-01-01"), pd.Timestamp("2007-12-31"))
    assert r.tolist() == [True, False, False]          # Monday 12-31 + 4 days = 2008-01-04 > block end
    r2 = C.week_rows(m, pd.Timestamp("2008-01-01"), pd.Timestamp("2010-12-31"))
    assert r2.tolist() == [False, False, True]


def test_block_sharpes_live_and_min_live():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((20, 3)) * 0.01 + 0.002
    live = np.ones((20, 3), bool)
    live[:15, 2] = False                                # market 2 only 5 live weeks
    masks = [np.r_[np.ones(10, bool), np.zeros(10, bool)], np.r_[np.zeros(10, bool), np.ones(10, bool)]]
    S = C.block_sharpes(W, live, masks, min_live=6)
    x = W[:10, 0]
    assert np.isclose(S[0, 0], x.mean() / x.std(ddof=1) * np.sqrt(52))
    assert np.isnan(S[0, 2]) and np.isnan(S[1, 2])


def test_spearman_and_rhos():
    x = np.arange(10.0)
    assert np.isclose(C.spearman(x, x ** 3), 1.0)
    assert np.isclose(C.spearman(x, -x), -1.0)
    assert np.isnan(C.spearman(x[:5], x[:5]))           # fewer than MIN_RHO_N markets
    S = np.vstack([x, x, -x])
    r = C.rhos(S)
    assert np.allclose(r, [1.0, -1.0]) and np.isclose(C.stat(S), 0.0)


def test_perm_world_keeps_class_multisets_and_nans():
    rng = np.random.default_rng(1)
    cls = np.array(["A"] * 5 + ["B"] * 5)
    S = rng.standard_normal((3, 10))
    S[1, 3] = np.nan
    X = C.perm_world(S, cls, rng)
    for b in range(3):
        for c in "AB":
            j = cls == c
            assert sorted(S[b, j][np.isfinite(S[b, j])]) == sorted(X[b, j][np.isfinite(X[b, j])])
    assert np.isnan(X[1, 3])


def test_ar0_world_draws_from_class_pool():
    rng = np.random.default_rng(2)
    cls = np.array(["A"] * 4 + ["B"] * 4)
    S = np.vstack([np.r_[np.full(4, 1.0), np.full(4, -1.0)]] * 3)
    X = C.ar0_world(S, cls, rng)
    assert (X[:, :4] == 1.0).all() and (X[:, 4:] == -1.0).all()


def test_demean_class_removes_class_means():
    cls = np.array(["A", "A", "B", "B"])
    S = np.array([[1.0, 3.0, 10.0, 12.0]])
    assert np.allclose(C.demean_class(S, cls), [[-1.0, 1.0, -1.0, 1.0]])


def test_plant_weekly_creates_persistence_and_perm_weekly_is_null():
    rng = np.random.default_rng(3)
    T, K = 312, 30
    W = rng.standard_normal((T, K)) * 0.01
    live = np.ones((T, K), bool)
    masks = [np.arange(T) < 156, np.arange(T) >= 156]
    cls = np.array(["A"] * 15 + ["B"] * 15)
    r_plant = [C.stat(C.block_sharpes(C.plant_weekly(W, live, masks, 2.0, rng), live, masks, 100)) for _ in range(20)]
    assert np.mean(r_plant) > 0.5
    X, L = C.perm_weekly(W, live, masks, cls, rng)
    assert np.allclose(np.sort(X[masks[0]].sum(axis=0)), np.sort(W[masks[0]].sum(axis=0)))


def test_filter_schedule_drop_rule_and_floor():
    mondays = pd.date_range("2005-01-03", "2011-12-26", freq="W-MON")
    K = 34
    rng = np.random.default_rng(4)
    W = pd.DataFrame(rng.standard_normal((len(mondays), K)) * 0.01, index=mondays)
    W.iloc[:, :10] += 0.01                              # 10 clearly good markets
    W.iloc[:, 10:] -= 0.01                              # 24 clearly bad markets
    live = pd.DataFrame(True, index=mondays, columns=W.columns)
    live.iloc[:, 33] = False                            # never live: not judged
    dates = pd.bdate_range("2005-01-03", "2011-12-30")
    uni = np.ones((len(dates), K), bool)
    sch = C.filter_schedule(W, live, dates, uni, years=(2011,), floor=30)
    d = sch[2011]
    assert not d["judged"][33] and not d["drop"][33]
    assert d["n_kept_live"] == 30                       # floor: 23 judged bad -> only 4 dropped (the worst four)
    assert d["drop"].sum() == 4 and d["drop"][:10].sum() == 0
    worst = np.argsort(d["sharpe"][10:33])[:4] + 10
    assert set(np.flatnonzero(d["drop"])) == set(worst)
    sch2 = C.filter_schedule(W, live, dates, uni, years=(2011,), floor=5)
    assert sch2[2011]["drop"].sum() == 23               # no floor binding: every judged bad market dropped


def test_mask_of_and_random_draws():
    dates = pd.bdate_range("2010-12-28", "2012-01-05")
    M = np.ones((len(dates), 6), np.int32)
    d = np.zeros(6, bool)
    d[[1, 4]] = True
    Mf = C.mask_of(dates, M, {2011: d})
    r11 = C.year_rows(dates, 2011)
    assert (Mf[r11][:, [1, 4]] == 0).all() and (Mf[~r11] == 1).all() and (Mf[r11][:, [0, 2, 3, 5]] == 1).all()
    rng = np.random.default_rng(5)
    judged = np.array([True, True, True, False, True, True])
    x = C.draw_rx(judged, 3, rng)
    assert x.sum() == 3 and not x[3]
    cls = np.array(["A", "A", "B", "B", "B", "A"])
    y = C.draw_rxc(judged, cls, {"A": 2, "B": 1}, rng)
    assert y[cls == "A"].sum() == 2 and y[cls == "B"].sum() == 1 and not y[3]


def test_d_cells_and_verdicts():
    idx = pd.bdate_range("2011-01-03", "2026-12-22")
    rng = np.random.default_rng(6)
    b = pd.Series(rng.standard_normal(len(idx)) * 0.01, index=idx)
    dc = C.d_cells(b, b)
    assert all(abs(dc[c]["D"]) < 1e-12 for c in C.CELLS)
    lines = {c: {"lo": -0.1, "hi": 0.1} for c in C.CELLS}
    cells = {c: {"D": 0.2} for c in C.CELLS}
    assert C.verdict_is(cells, lines) == "supports" and C.verdict_ho("supports", cells, lines) == "supports"
    cells["P2"]["D"] = -0.2
    assert C.verdict_is(cells, lines) == "inconclusive"
    assert C.trait_verdict(0.3, {"lo": -0.1, "hi": 0.2}) == "supports"
    assert C.trait_verdict(-0.3, {"lo": -0.1, "hi": 0.2}) == "contradicts"
