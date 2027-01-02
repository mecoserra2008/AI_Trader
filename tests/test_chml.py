"""Offline tests for CHML's pure pieces (no data files are read)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.chml import common as C

DAY, H1 = C.DAY, C.H1


def test_feature_orientation():
    side = np.array([1, -1, 1, -1])
    assert np.allclose(C.fund_side(np.array([0.9, 0.9, 0.1, 0.1]), side), [0.9, 0.1, 0.1, 0.9])
    gu, gd = np.array([0.2, 1.0, 3.0]), np.array([2.0, 0.4, 0.5])
    g = C.drv_gap(gu, gd, np.array([0, 1, -1, 2]), np.array([1, -1, 1, -1]))
    assert np.allclose(g[[0, 1, 3]], [0.2, 0.4, 0.5]) and np.isnan(g[2])
    z = C.zone_d(np.array([1.0, 50.0, np.nan]), np.array([3.0, 2.0, 1.0]), np.array([1, 1, -1]))
    assert np.allclose(z, [1.0, 10.0, 1.0])
    assert np.allclose(C.s_m(np.array([2, -1, 0]), np.array([1, 0, -1]), np.array([1, 1, 0])), [4, 1, 0])


def test_purge_and_inner_split():
    o = C.ms(2024, 1, 1)
    t = np.array([o - 31 * DAY - 72 * H1, o - 30 * DAY - 72 * H1, o - 30 * DAY - 71 * H1, o])
    assert C.train_mask(t, o).tolist() == [True, True, False, False]
    tt = np.arange(C.ms(2022, 1, 1), o, DAY)
    tr = C.train_mask(tt, o)
    itr, va = C.inner_split(tt, tr, o)
    assert va.any() and itr.any() and not (itr & va).any()
    assert tt[itr].max() + 72 * H1 <= tt[va].min() - 30 * DAY
    assert (tt[va] + 72 * H1 <= o - 30 * DAY).all()


def test_thin_mask_keeps_midnight():
    t = np.array([C.ms(2024, 1, 1), C.ms(2024, 1, 1) + 4 * H1, C.ms(2024, 1, 2)])
    assert C.thin_mask(t).tolist() == [True, False, True]


def test_prep_uses_training_statistics_only():
    Xtr = np.array([[0.0, 1.0], [2.0, np.nan], [4.0, 3.0]] * 40)
    Xte = np.array([[1000.0, np.nan]])
    A, (B,) = C.prep(Xtr, [Xte])
    assert np.allclose(A.mean(0), 0, atol=1e-9)
    assert np.isfinite(B).all() and B[0, 0] <= A[:, 0].max() + 1e-9


def test_logloss_and_cr1():
    y = np.array([1.0, 0.0])
    assert np.allclose(C.logloss_i(y, np.array([0.5, 0.5])), np.log(2))
    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 1, 4000)
    blk = np.repeat(np.arange(40), 100)
    m, se, t = C.cr1_t(d, blk)
    assert abs(m - d.mean()) < 1e-12 and 0.005 < se < 0.03 and np.isfinite(t)


def test_shift_perm_separates_by_90_days():
    rng = np.random.default_rng(1)
    t = np.r_[np.arange(0, 800) * DAY, np.arange(0, 500) * DAY]
    sym = np.r_[np.zeros(800, int), np.ones(500, int)]
    p = C.shift_perm(sym, t, rng)
    assert sorted(p.tolist()) == list(range(len(t)))
    assert (sym[p] == sym).all()
    assert (np.abs(t[p] - t) >= 90 * DAY).mean() >= 0.95


def test_pipeline_recovers_signal_and_not_noise():
    rng = np.random.default_rng(2)
    n = 6000
    t = (C.ms(2021, 1, 1) // DAY + (np.arange(n) * 2200) // n) * DAY   # midnight states over ~6 years
    X = rng.normal(size=(n, len(C.FEATS)))
    S = rng.integers(0, 3, n).astype(float)
    z = 1.5 * X[:, 3]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    orig = [(C.ms(2023, 1, 1), C.ms(2024, 1, 1)), (C.ms(2024, 1, 1), C.ms(2025, 1, 1))]
    r = C.pipeline(X, y, S, t, orig, fams=("logit", "ridge"))
    m = np.isfinite(r["p_model"])
    d = C.logloss_i(y[m], r["p_base"][m]) - C.logloss_i(y[m], r["p_model"][m])
    assert d.mean() > 0.05
    y0 = (rng.random(n) < 0.5).astype(float)
    r0 = C.pipeline(X, y0, S, t, orig, fams=("logit", "ridge"))
    d0 = C.logloss_i(y0[m], r0["p_base"][m]) - C.logloss_i(y0[m], r0["p_model"][m])
    assert abs(d0.mean()) < 0.02


def test_mlp_batched_seeds_learn():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 4))
    y = (X[:, 0] * X[:, 1] > 0).astype(float)
    (p,) = C.mlp_fit_predict(X, y, [X], seeds=(0, 1))
    assert p.shape == (2, 3000)
    acc = ((p.mean(0) > 0.5) == (y > 0.5)).mean()
    assert acc > 0.8


def test_power_shift():
    d = np.zeros(100)
    se = np.ones(100)
    assert C.power(d, se, 1.0, 2.0) == 1.0 and C.power(d, se, 1.0, 0.5) == 0.0
