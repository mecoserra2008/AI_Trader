"""TRX: OLS-as-attention identity, sharpened attention regression, rules, P&L engine parity, features."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import trx_features as F
from ai_trader.research import trx_models as M
from ai_trader.research import trx_rules as R


def _design(n=400, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    y = X @ rng.standard_normal(p) + 0.5 + rng.standard_normal(n)
    return X, y


def test_attention_form_equals_ols():
    X, y = _design()
    Xq = np.random.default_rng(1).standard_normal((50, X.shape[1]))
    X1, Xq1 = M.add1(X), M.add1(Xq)
    beta = M.ols_beta(X1, y)
    W = M.attention_weights(Xq1, X1)
    np.testing.assert_allclose(W @ y, Xq1 @ beta, atol=1e-8)
    np.testing.assert_allclose(M.attention_predict(Xq1, X1, y[:, None])[:, 0], Xq1 @ beta, atol=1e-8)
    # with an intercept in X the OLS attention weights of each query sum to one (but can be negative)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-8)
    assert (W < 0).any()


def test_attention_in_sample_hat_matrix():
    X, _y = _design(n=120, p=3)
    X1 = M.add1(X)
    H = M.attention_weights(X1, X1)
    np.testing.assert_allclose(H, H.T, atol=1e-10)
    np.testing.assert_allclose(np.trace(H), X1.shape[1], atol=1e-8)


def test_ar_limits_and_convexity():
    X, y = _design(n=300, p=4)
    Xq = X[:20] + 0.01
    X1, Xq1 = M.add1(X), M.add1(Xq)
    A = M.gram_inv(X1)
    Y = np.c_[y, (y > 0).astype(float)]
    g = M.ar_grid(Xq1, X1, Y, A, taus=(1e-9, 4.0), ms=(25, 0))
    # tau -> 0 over all rows: the plain training mean
    np.testing.assert_allclose(g[(1e-9, 0)], np.tile(Y.mean(axis=0), (20, 1)), atol=1e-6)
    # convex combination: inside the range of the training outcomes, probabilities in [0, 1]
    for p in g.values():
        assert (p[:, 0] >= y.min() - 1e-9).all() and (p[:, 0] <= y.max() + 1e-9).all()
        assert (p[:, 1] >= -1e-12).all() and (p[:, 1] <= 1 + 1e-12).all()
    w = M.ar_weights(Xq1[0], X1, A, 4.0, 25)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all() and (w > 0).sum() == 25
    np.testing.assert_allclose(w @ y, g[(4.0, 25)][0, 0], atol=1e-8)


def test_knn_grid_mean_of_neighbours():
    X = np.arange(10, dtype=float)[:, None]
    Y = np.c_[np.arange(10, dtype=float)]
    out = M.knn_grid(np.array([[0.2]]), X, Y, ks=(3,))
    assert out[3][0, 0] == pytest.approx(1.0)


def test_rules_basic():
    n = 400
    c = np.r_[np.full(150, 1.0), np.exp(np.linspace(0, 1, n - 150))]   # flat, then a steady uptrend (ATR needs a fresh break)
    h, lo, o = c * 1.001, c * 0.999, c
    s = R.signals(o, h, lo, c)
    assert np.isnan(s["ew"][: R.WARM]).all()
    for k in R.RULES:
        assert s[k][-1] == 1.0, k
    assert s["ew"][-1] == 1.0
    d = R.donchian(np.r_[np.ones(30), 2.0, np.ones(5) * 0.5], np.r_[np.ones(30), 2.0, np.ones(5) * 0.5] * 0.99,
                   np.r_[np.ones(30), 2.0, np.ones(5) * 0.5], 20)
    assert d[30] == 1.0 and d[31] == -1.0                 # breakout up, then a close below the 20-bar low flips


def test_atr_trailing_stop_exits():
    c = np.r_[np.ones(40) * 100, np.linspace(100, 130, 20), np.linspace(130, 100, 30)]
    h, lo = c + 0.5, c - 0.5
    a = R.atr_channel(h, lo, c, 2.0)
    assert np.nanmax(a) == 1.0
    assert a[-1] <= 0.0


def test_lev_path_matches_strategy_pnl():
    from ai_trader.research.evaluate import strategy_pnl

    rng = np.random.default_rng(3)
    n = 300
    s = np.sign(rng.standard_normal(n)) * (rng.random(n) > 0.3)
    sig = 0.01 + 0.005 * rng.random(n)
    fwd = 0.01 * rng.standard_normal(n)
    fr = pl.DataFrame({"event_ts": pl.Series(np.arange(n) * 3_600_000).cast(pl.Datetime("ms")), "sigma_next": sig, "fwd_ret": fwd})
    ref = strategy_pnl(fr, pl.Series(s), cost_bps=7.5)
    lev = R.lev_path(s, sig)
    pnl = lev * fwd - 7.5e-4 * np.abs(np.diff(np.r_[0.0, lev]))
    np.testing.assert_allclose(pnl, ref["pnl"].to_numpy(), atol=1e-12)


def test_trades_sum_to_book_pnl():
    rng = np.random.default_rng(4)
    n = 200
    lev = np.repeat(rng.choice([-2.0, 0.0, 1.5], 20), 10)
    ret = 0.01 * rng.standard_normal(n)
    cost = np.full(n, 1e-3)
    gross = lev * ret
    book = gross - cost * np.abs(np.diff(np.r_[0.0, lev]))
    tr = R.trades(np.arange(n), lev, gross, cost)
    tot = sum(t[1] for t in tr)
    # the last bar's exit is charged inside the trade list but not in the book (no bar after the sample)
    extra = cost[-1] * abs(lev[-1])
    assert tot == pytest.approx(book.sum() - extra, abs=1e-12)


def test_features_vr_ac_and_er():
    rng = np.random.default_rng(5)
    r = rng.standard_normal(5000)
    vr, ac = F.vr_ac(r)
    assert abs(np.nanmean(vr) - 1.0) < 0.05 and abs(np.nanmean(ac)) < 0.03
    lc = np.cumsum(np.ones(50))
    er = F.eff_ratio(lc, 10)
    assert er[-1] == pytest.approx(1.0)


def test_quarter_starts():
    lo = int(datetime(2022, 2, 10, tzinfo=UTC).timestamp() * 1000)
    hi = int(datetime(2022, 12, 31, tzinfo=UTC).timestamp() * 1000)
    q = M.quarter_starts(lo, hi)
    assert [datetime.fromtimestamp(t / 1000, UTC).month for t in q] == [4, 7, 10]


def test_spy_refused():
    from ai_trader.research import trx_data as D

    with pytest.raises(ValueError):
        D.refuse_spy(["BTCUSDT", "SPYUSDT"])
