"""Tests for the OFX modules (order flow by trader type): point-in-time features, compositions, scores, models."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research import ofx_data as D
from ai_trader.research import ofx_models as M
from ai_trader.research import ofx_windows as W


def _orders(n: int = 400, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ms = np.sort(rng.integers(0, 3_600_000, n)).astype(np.int64) + D.day0_ms("2026-10-09")
    px = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], n))
    lp = px + rng.choice([0, 0, 0.01, 0.02], n)
    size = rng.choice([1.0, 2.0, 0.37, 5.0], n)
    return pl.DataFrame({"ms": ms, "side": rng.choice([-1, 1], n).astype(np.int8), "size": size, "notional": size * px,
                         "n_prints": rng.integers(1, 5, n).astype(np.int32), "first_price": px, "last_price": lp})


def test_day_plan_and_segments():
    assert len(D.plan()) == 8 * 28 + 15 * 16
    assert all(d < D.CUTOFF for d in D.FIT_CORE) and all(d >= D.CUTOFF for d in D.HOLD_CORE)
    assert set(D.FIT_REST) <= set(D.FIT_CORE) and set(D.HOLD_REST) <= set(D.HOLD_CORE)
    assert D.segment_of("2026-06-30") == "llm_in_sample" and D.segment_of("2026-07-01") == "clean_holdout"


def test_print_features_are_point_in_time():
    o = _orders()
    f1 = D.print_features(o, 0.01)
    # change the last 100 prints: features of the first 300 must not move
    o2 = o.with_columns(pl.when(pl.int_range(pl.len()) >= 300).then(pl.col("notional") * 7).otherwise(pl.col("notional")).alias("notional"),
                        pl.when(pl.int_range(pl.len()) >= 300).then(pl.col("size") * 3).otherwise(pl.col("size")).alias("size"))
    f2 = D.print_features(o2, 0.01)
    for c in ("rel_not", "dt_same", "react", "dt_clip", "clip_cv", "ticks", "nfills", "burst", "clip"):
        np.testing.assert_allclose(f1[c].to_numpy()[:300], f2[c].to_numpy()[:300], rtol=1e-6, err_msg=c)


def test_reaction_and_clip_gaps():
    ms = np.array([0, 10, 20, 50, 51])
    fp = np.array([1.0, 1.0, 1.1, 1.1, 1.1])
    lp = np.array([1.0, 1.0, 1.1, 1.2, 1.2])
    r = D.reaction_ms(ms, fp, lp)
    # print 2 changed the price at 20 ms; print 3 sweeps at 50; print 4 reacts 1 ms after print 3
    assert r[3] == 30 and r[4] == 1
    g, cv = D.clip_gaps(np.array([0, 100, 200, 300, 400]), np.ones(5, np.int8), np.ones(5))
    assert g[1] == 100 and cv[-1] == pytest.approx(0.0)


def test_trailing_median_uses_only_past():
    x = np.arange(100, dtype=float)
    m = D.trailing_median_prev(x, w=10, min_n=5)
    assert m[50] == pytest.approx(np.median(x[40:50]))


def test_tv_distance_and_permutation_keeps_sides():
    b = np.array([[1.0, 0.0], [0.5, 0.5]])
    s = np.array([[0.0, 1.0], [0.5, 0.5]])
    np.testing.assert_allclose(W.tv_distance(b, s), [1.0, 0.0])
    rng = np.random.default_rng(1)
    win = np.repeat(np.arange(3), 50)
    buy = rng.random(150) > 0.5
    Wt = rng.random((150, 3))
    idx = np.lexsort((rng.random(150), win))
    assert all(buy[idx][win == j].sum() == buy[win == j].sum() for j in range(3))
    d0 = W.permuted_tv(win, buy, Wt, 3, 5, rng)
    assert np.all((d0 >= 0) & (d0 <= 1))


def test_grid_last_forward_fills():
    d0 = 0
    out = W.grid_last(np.array([5_000, 25_000]), np.array([1.0, 2.0]), d0, 10_000)
    assert out[0] == 1.0 and out[1] == 1.0 and out[2] == 2.0 and out[-1] == 2.0


def test_scores():
    P = np.array([[1.0, 0, 0, 0, 0], [0.2] * 5])
    y = np.array([0, 4])
    assert M.rps(P, y)[0] == pytest.approx(0.0)
    assert M.log_score(P, y)[1] == pytest.approx(-np.log(0.2))
    assert M.brier(P, y)[0] == pytest.approx(0.0)


def test_dm_and_holm():
    rng = np.random.default_rng(2)
    ts = np.repeat(np.arange(500), 3)
    base = rng.random(1500) + 0.1
    model = base - 0.05
    r = M.dm_test(base, model, ts, 5)
    assert r["mean_d"] > 0 and r["p_one"] < 0.01
    h = M.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert h == {"a": True, "b": False, "c": False}


def _ordinal_data(n=4000, seed=3, po=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    eta = X @ np.array([1.0, -0.5, 0.0])
    if not po:
        eta = eta + 1.5 * X[:, 2] * (rng.random(n) > 0.5)
    lat = eta + rng.logistic(size=n)
    y = np.digitize(lat, [-2, -0.7, 0.7, 2])
    return X, y


def test_cumlogit_recovers_slopes_and_probs_sum_to_one():
    X, y = _ordinal_data()
    m = M.CumLogit(5).fit(X, y)
    b = m._p[1].detach().numpy()
    assert b[0] > 0.7 and b[1] < -0.3 and abs(b[2]) < 0.2
    P = m.predict_proba(X)
    np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-9)
    ppo = M.CumLogit(5, np_idx=[2]).fit(X, y)
    np.testing.assert_allclose(ppo.predict_proba(X).sum(1), 1.0, atol=1e-9)


def test_brant_does_not_reject_po_data():
    X, y = _ordinal_data(n=3000)
    r = M.brant(X, y, 5, ["a", "b", "c"])
    assert r["omnibus"]["p"] > 0.001


def test_nested_logit_probabilities():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1500, 2))
    y = rng.integers(0, 5, 1500)
    m = M.NestedLogit(5, [[0, 1], [2], [3, 4]]).fit(X, y)
    P = m.predict_proba(X)
    np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-8)
    assert all(0.05 <= lam <= 1.0 for lam in m.lam_)


def test_holm_and_folds_have_no_overlap():
    df = pl.DataFrame({"date": ["2025-08-31", "2025-09-02", "2025-09-05", "2025-09-10", "2025-11-19", "2026-10-09"],
                       "split": ["FIT"] * 5 + ["HOLD"]})
    fs = M.folds(df)
    assert [f[0] for f in fs] == ["WF:2025-11-19", "HOLD"]
    for _, tr, te in fs:
        assert not np.any(tr & te)
