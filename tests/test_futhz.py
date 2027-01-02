"""Offline tests for FUTHZ (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as C


def _panel(W=300, K=6, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((W, K))
    Z[:20, 0] = np.nan
    return Z


def test_regressor_sum_and_coverage():
    Z = np.arange(1.0, 11.0)[:, None]
    X = C.regressor(Z, 4, "level")
    assert np.isnan(X[2, 0])
    assert np.isclose(X[3, 0], (1 + 2 + 3 + 4) / 2.0)
    S = C.regressor(-Z, 4, "sign")
    assert S[5, 0] == -1.0


def test_fe_b_matches_dummy_ols():
    rng = np.random.default_rng(1)
    W, K = 200, 4
    X = rng.standard_normal((W, K))
    Y = 0.3 * X + rng.standard_normal((W, K)) + np.arange(K)[None, :]
    Y[5, 2] = np.nan
    rows = np.ones(W, bool)
    b = C.fe_b(X, Y, rows)
    m = np.isfinite(Y)
    x = X[m]
    y = Y[m]
    D = np.column_stack([x] + [(np.where(m)[1] == k).astype(float) for k in range(K)])
    beta = np.linalg.lstsq(D, y, rcond=None)[0]
    assert abs(b - beta[0]) < 1e-10
    d = C.fe_diag(X, Y, rows)
    assert abs(d["b"] - b) < 1e-10


def test_weighted_and_signflip_consistency():
    rng = np.random.default_rng(2)
    W, K = 120, 5
    X = np.sign(rng.standard_normal((W, K)))
    Y = rng.standard_normal((W, K))
    rows = np.ones(W, bool)
    G = np.ones((1, W))
    assert abs(C.fe_weighted(X, Y, rows, G)[0] - C.fe_b(X, Y, rows)) < 1e-12
    S = np.ones((1, W))
    assert abs(C.fe_signflip(X, Y, rows, S)[0] - C.fe_b(X, Y, rows)) < 1e-12
    S2 = -np.ones((1, W))
    assert abs(C.fe_signflip(X, Y, rows, S2)[0] + C.fe_b(X, Y, rows)) < 1e-12


def test_boots_centred():
    rng = np.random.default_rng(3)
    Z = _panel()
    X = C.regressor(Z, 4, "sign")
    Y = C.target(Z)
    rows = np.ones(len(Z), bool)
    wb = C.week_boot(X, Y, rows, 200, rng)
    mb = C.market_boot(X, Y, rows, 200, rng)
    assert abs(np.nanmedian(wb)) < 0.05 and abs(np.nanmedian(mb)) < 0.05
    cnt = C.counts_from_index(np.array([[0, 0, 2]]), 3)
    assert cnt.tolist() == [[2.0, 0.0, 1.0]]


def test_holm_and_verdict():
    h = C.holm({1: 0.01, 4: 0.02, 26: 0.03, 52: 0.04})
    assert abs(h[1] - 0.04) < 1e-12 and abs(h[4] - 0.06) < 1e-12 and abs(h[52] - 0.06) < 1e-12
    lines = {L: {c: (-0.01, 0.01) for c in C.PER} for L in C.TEST_LAGS}
    b = {L: {c: (0.05 if L in C.SLOW else -0.05) for c in C.PER} for L in C.TEST_LAGS}
    pv = {L: {c: {"pos": 0.001, "neg": 0.001} for c in C.PER} for L in C.TEST_LAGS}
    assert C.tsm_verdict(b, lines, pv)["verdict"] == "supports"
    pv2 = {L: {c: {"pos": 0.04, "neg": 0.04} for c in C.PER} for L in C.TEST_LAGS}
    assert C.tsm_verdict(b, lines, pv2)["verdict"] == "inconclusive"     # Holm fails
    b3 = {L: {c: 0.05 for c in C.PER} for L in C.TEST_LAGS}
    assert C.tsm_verdict(b3, lines, pv)["verdict"] == "contradicts"


def test_speed_map_and_weights():
    assert [C.lag_to_speed(L) for L in C.LAGS] == [0, 0, 0, 1, 2]
    w = C.tilt_weights({1: -0.01, 4: 0.0, 13: 0.01, 26: 0.02, 52: 0.01})
    assert np.allclose(w, [0.25, 0.5, 0.25])
    assert np.allclose(C.tilt_weights({L: -1.0 for L in C.LAGS}), 1 / 3)


def test_wkrev_book_costs():
    W, K = 120, 3
    dates = pd.date_range("2010-01-08", periods=W, freq="W-FRI")
    rng = np.random.default_rng(4)
    P = {"Z": rng.standard_normal((W, K)), "R": 0.01 * rng.standard_normal((W, K)), "SD": np.full((W, K), 0.01),
         "cfrac": np.full((W, K), 1e-4), "roll": np.zeros((W, K), bool), "dates": dates}
    sig = np.ones((W, K))
    b0 = C.wkrev_book(P, sig, cost_mult=0.0)
    b1 = C.wkrev_book(P, sig, cost_mult=1.0)
    assert np.allclose(b0["net"].dropna(), b0["gross"].dropna())
    assert (b1["net"].dropna() <= b0["net"].dropna() + 1e-15).all()


def test_planted_world_recovers_slope():
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((1500, 20))
    Xs = {L: C.regressor(Z, L, "sign") for L in C.LAGS}
    Y = C.target(Z)
    Yp = C.planted_Y(Xs, Y, 300, {52: 0.2})
    assert abs(C.fe_b(Xs[52], Yp, np.ones(1500, bool)) - 0.2) < 0.03
