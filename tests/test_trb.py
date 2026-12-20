"""Tests for block TRB (multi-pair trend book): core statistics, constructions and point-in-time weight estimation."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ai_trader.research import trb_core as K
from ai_trader.research import trb_run as TR


def test_masked_corr_matches_pairwise_and_counts():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 4))
    X[:, 1] += 0.5 * X[:, 0]
    M = rng.random((300, 4)) > 0.2
    C, n = K.masked_corr(X, M)
    for i in range(4):
        for j in range(4):
            m = M[:, i] & M[:, j]
            assert n[i, j] == m.sum()
            if i != j:
                assert abs(C[i, j] - np.corrcoef(X[m, i], X[m, j])[0, 1]) < 1e-10
    # bootstrap multiplicities == repeated rows
    idx = rng.integers(0, 300, 300)
    c = K.counts(idx, 300)
    Cb, _ = K.masked_corr(X, M, c)
    Cr, _ = K.masked_corr(X[idx], M[idx])
    assert np.allclose(Cb, Cr, equal_nan=True)


def test_enb_bounds():
    assert abs(K.enb(np.eye(7)) - 7) < 1e-9
    assert abs(K.enb(np.ones((5, 5))) - 1) < 1e-9
    R = np.full((4, 4), 0.5) + 0.5 * np.eye(4)
    assert 1 < K.enb(R) < 4


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(1)
    ix = K.stat_boot_idx(5000, 20, rng)
    assert len(ix) == 5000 and ix.min() >= 0 and ix.max() < 5000
    breaks = np.mean(np.diff(ix) % 5000 != 1)
    assert 0.03 < breaks < 0.08                         # ~ 1/20 new blocks


def test_erc_equal_risk_and_hrp_diagonal_is_ivp():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((200, 6))
    S = np.cov(A @ (np.eye(6) + 0.3 * rng.standard_normal((6, 6))), rowvar=False)
    w = K.w_erc(S)
    rc = K.risk_contrib(w, S)
    assert abs(w.sum() - 1) < 1e-12 and (w > 0).all()
    assert np.max(np.abs(rc - 1 / 6)) < 1e-6
    d = np.array([1.0, 4.0, 9.0, 0.25])
    h = K.w_hrp(np.diag(d))
    ivp = (1 / d) / (1 / d).sum()
    assert np.allclose(h, ivp)
    h2 = K.w_hrp(S)
    assert abs(h2.sum() - 1) < 1e-12 and (h2 > 0).all()


def test_shrink_psd_unit_diag_and_psd():
    R = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1.0]])           # not PSD
    Rs = K.shrink_psd(R, 0.5)
    assert np.allclose(np.diag(Rs), 1)
    assert np.linalg.eigvalsh(Rs).min() > 0


def test_ols_nw_coefficients():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((500, 2))
    y = 0.1 + x @ np.array([0.5, -0.2]) + rng.standard_normal(500) * 0.1
    o = K.ols_nw(y, x, 5)
    b = np.linalg.lstsq(np.column_stack([np.ones(500), x]), y, rcond=None)[0]
    assert np.allclose(o["b"], b)
    assert o["t"][0] > 5


def test_inv_vol_portfolio_point_in_time():
    rng = np.random.default_rng(4)
    F = rng.standard_normal((200, 3)) * np.array([1.0, 2.0, 0.5])
    F[:30, 2] = np.nan
    p1, W1 = TR.inv_vol_portfolio(F)
    F2 = F.copy()
    F2[150:] *= 10
    p2, W2 = TR.inv_vol_portfolio(F2)
    assert np.allclose(W1[:151], W2[:151], equal_nan=True)                 # weights at t use days < t only
    assert np.isnan(W1[:60]).all()
    row = W1[120]
    assert abs(np.nansum(row) - 1) < 1e-12 and row[1] < row[0] < row[2]


def test_day_weights_use_only_past_bars():
    rng = np.random.default_rng(5)
    S = rng.standard_normal((400, 5)) * 0.01
    A = np.ones((400, 5), bool)
    A[:, 4] = False
    A[300:, 4] = True                                   # new pair, no history -> median weight
    w1 = TR.day_weights(S, A, 300, 306, 90)
    S2 = S.copy()
    S2[300:] *= 50
    w2 = TR.day_weights(S2, A, 300, 306, 90)
    for c in TR.CONS:
        assert np.allclose(w1[c], w2[c], equal_nan=True)
    assert np.isfinite(w1["erc"][4]) and abs(w1["erc"][4] - np.median(w1["erc"][:4])) < 1e-12


def test_sunday_index():
    d = int(datetime(2026, 12, 13, tzinfo=UTC).timestamp() // 86400)        # a Sunday
    assert (d + 3) % 7 == 6


def test_portfolio_eval_starts_when_all_streams_warm():
    import polars as pl
    rng = np.random.default_rng(6)
    n = 400
    a = rng.standard_normal(n)
    b = rng.standard_normal(n) * 0.01
    b[:200] = np.nan                                     # stream b starts on day 200, warm from day 260
    f = pl.DataFrame({"day": np.arange(19000, 19000 + n), "A": a, "B": b})
    r = TR.portfolio_eval(f, ["A", "B"], 19000 + n, reps=50)
    assert r["start_day"] == 19000 + 260
