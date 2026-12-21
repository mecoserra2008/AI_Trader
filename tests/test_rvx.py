"""Tests for the RVX pure core (block RVX, registered 10e631d)."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research import rvx_core as K


def test_back_sum_rescales_and_requires_coverage():
    a = np.array([1.0, 1.0, np.nan, 1.0, 1.0, 1.0])
    out = K.back_sum(a, 5)
    assert np.isnan(out[:4]).all()
    assert math.isclose(out[4], 4 * 5 / 4)            # 4 of 5 finite (80 %): rescaled
    assert math.isclose(out[5], 4 * 5 / 4)
    assert np.isnan(K.back_sum(np.array([1.0, np.nan, np.nan, 1.0, 1.0]), 5)[4])   # 60 % < 80 %


def test_fwd_sum_all_needs_every_value():
    a = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    out = K.fwd_sum_all(a, 2)
    assert out[0] == 5.0 and np.isnan(out[1]) and np.isnan(out[2]) and np.isnan(out[3]) and np.isnan(out[4])


def test_lag_matrix_alignment_no_lookahead():
    x = np.arange(6, dtype=float)
    M = K.lag_matrix(x, 3)
    assert M[5].tolist() == [5.0, 4.0, 3.0]
    assert np.isnan(M[1, 2])


def test_designs_use_only_past_hours():
    n = 900
    rng = np.random.default_rng(0)
    rv_by, rv_bn = rng.lognormal(size=n), rng.lognormal(size=n)
    origin = (np.arange(n) + 1) * K.HOUR
    cal = np.zeros((n, 2))
    X = K.designs(4, origin, rv_by, rv_bn, np.zeros(n), np.zeros(n), cal)
    rv2 = rv_by.copy()
    rv2[800:] *= 100                                    # change the future of row 799
    X2 = K.designs(4, origin, rv2, rv_bn, np.zeros(n), np.zeros(n), cal)
    for k in X:
        assert np.allclose(X[k][:800], X2[k][:800], equal_nan=True)
    assert X["M0"].shape[1] == 1 + 3 + 6 + 2 and X["M2"].shape[1] == 1 + 48 + 23 and X["M3"].shape[1] == 1 + 96 + 23


def test_hod_and_diurnal():
    ms = np.array([0, 5 * K.HOUR, 23 * K.HOUR])
    D = K.hod_dummies(ms)
    assert D[0].sum() == 0 and D[1, 4] == 1 and D[2, 22] == 1
    assert K.diurnal_block(ms, 24).shape == (3, 0)


def test_gram_ols_matches_lstsq_and_purges_by_bucket():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(600), rng.normal(size=(600, 2))])
    y = X @ np.array([0.5, 1.0, -2.0]) + rng.normal(size=600) * 0.1
    bucket = np.repeat([10, 11, 12], 200)
    g = K.Gram(3)
    g.add(X, y, bucket)
    f = K.fit_at(g, 12, ridge=False, min_rows=0)             # uses buckets 10, 11 only
    b_ref = np.linalg.lstsq(X[:400], y[:400], rcond=None)[0]
    assert np.allclose(f["b"], b_ref)
    e = y[:400] - X[:400] @ b_ref
    assert math.isclose(f["s2"], e @ e / (400 - 3), rel_tol=1e-8)
    assert K.fit_at(g, 10, ridge=False, min_rows=0) is None


def test_ridge_small_alpha_equals_ols_and_shrinks():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(500), rng.normal(size=(500, 3)) * [1, 10, 100]])
    y = X @ np.array([1.0, 0.3, 0.02, 0.001]) + rng.normal(size=500)
    G, c = X.T @ X, X.T @ y
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(K.ridge_from_gram(G, c, 1e-12), b0, atol=1e-6)
    bh = K.ridge_from_gram(G, c, 10.0)
    # heavy penalty: slopes near 0, intercept near mean(y)
    assert np.all(np.abs(bh[1:] * X[:, 1:].std(0)) < np.abs(b0[1:] * X[:, 1:].std(0)) + 1e-12)
    assert abs(X.mean(0) @ bh - y.mean()) < 1e-8


def test_month_index_and_start():
    ms = np.array([1751328000000])                         # 2025-07-01
    m = int(K.month_index(ms)[0])
    assert K.month_start_ms(m) == 1751328000000
    assert int(K.month_index(np.array([1751328000000 - 1]))[0]) == m - 1


def test_qlike_minimum_at_truth():
    rv = np.array([2.0])
    assert K.qlike(rv, np.array([2.0]))[0] == 0.0
    assert K.qlike(rv, np.array([1.0]))[0] > 0 and K.qlike(rv, np.array([3.0]))[0] > 0


def test_kupiec_and_christoffersen():
    miss = np.r_[np.ones(10), np.zeros(90)]
    r = K.kupiec(miss)
    assert math.isclose(r["miss"], 0.1) and r["lr"] < 1e-9
    r2 = K.kupiec(np.r_[np.ones(30), np.zeros(70)])
    assert r2["p"] < 0.001
    grp = np.zeros(100, int)
    idx = np.arange(100)
    c = K.christoffersen(miss, grp, idx)                 # clustered misses -> dependence
    assert c["n11"] == 9 and c["p"] < 0.001


def test_coverage_error_test_direction():
    rng = np.random.default_rng(3)
    day = np.repeat(np.arange(100), 50)
    a = (rng.random(5000) < 0.20).astype(float)          # far from 10 %
    b = (rng.random(5000) < 0.10).astype(float)          # nominal
    r = K.coverage_error_test(a, b, day, B=499)
    assert r["D"] > 0 and r["p"] < 0.05 and r["p_opp"] > 0.95


def test_sharpe_noninf_identical_streams():
    rng = np.random.default_rng(4)
    x = rng.normal(0.01, 1, 2000)
    r = K.sharpe_noninf(x, x, ann=math.sqrt(2190), reps=200)
    assert r["diff"] == 0 and r["noninferior"]
