"""XBWB tests: Black-76, implied vol, SVI recovery, var-swap / BKM moments, delta strikes, BWB max loss, inverse-option
forward recovery, SPX expiry rule."""

import math
from datetime import date

import numpy as np

from ai_trader.research.xbwb import surface as S
from ai_trader.research.xbwb.build_btc import solve_forward
from ai_trader.research.xbwb.engine import expiry_payoff_min


def test_put_call_parity_and_iv_roundtrip():
    F, K, s, T = 100.0, np.array([80.0, 100.0, 120.0]), 0.3, 0.5
    c = S.b76(F, K, s, T, 1)
    p = S.b76(F, K, s, T, -1)
    assert np.allclose(c - p, F - K, atol=1e-9)
    iv = S.implied_vol(p, F, K, T, -1)
    assert np.allclose(iv, s, atol=1e-6)


def test_svi_fit_recovers_parameters():
    T = 0.4
    true = {"kind": "svi", "T": T, "p": [0.02, 0.15, -0.4, 0.05, 0.2]}
    k = np.linspace(-1.0, 0.8, 25)
    ivs = S.iv(true, k)
    fit = S.fit_svi(k, ivs, T, np.ones_like(k))
    assert fit is not None
    assert np.max(np.abs(S.iv(fit, k) - ivs)) < 2e-3


def test_flat_smile_moments():
    sm = S.spx_smile(0.25, 0.0, 0.25, "zero")
    vs, sk = S.moments(sm, 0.25)
    assert abs(vs - 0.0625) < 5e-4
    assert abs(sk) < 0.05


def test_negative_skew_gives_negative_bkm_skewness():
    sm = S.spx_smile(0.18, -0.2, 30 / 365, "half")
    _, sk = S.moments(sm, 30 / 365)
    assert sk < -0.5


def test_strike_for_delta_consistent():
    sm = S.spx_smile(0.2, -0.15, 0.3, "half")
    F = 5000.0
    K = S.strike_for_delta(sm, F, -0.20)
    s = float(S.iv(sm, math.log(K / F)))
    assert abs(float(S.b76_delta(F, K, s, 0.3, -1)) + 0.20) < 1e-5


def test_bwb_max_loss():
    K = np.array([95.0, 90.0, 75.0])
    cp = -np.ones(3)
    q = np.array([1.0, -2.0, 1.0])
    credit = 0.5
    ml = -expiry_payoff_min(K, cp, q, 100.0, credit, "zero")
    assert abs(ml - ((90 - 75) - (95 - 90) - credit)) < 1e-12


def test_backspread_max_loss_at_long_strike():
    K = np.array([95.0, 85.0])
    cp = -np.ones(2)
    q = np.array([-1.0, 2.0])
    ml = -expiry_payoff_min(K, cp, q, 100.0, -0.3, "zero")
    assert abs(ml - (10 + 0.3)) < 1e-12


def test_inverse_option_forward_recovery():
    F, K, s, T = 41000.0, np.array([30000.0, 50000.0]), np.array([0.7, 0.6]), 0.4
    cp = np.array([-1.0, 1.0])
    price_btc = S.b76(F, K, s, T, cp) / F
    Fh = solve_forward(price_btc, K, s, T, cp, np.array([40000.0, 40000.0]))
    assert np.allclose(Fh, F, rtol=1e-6)


def test_spx_third_friday_expiry():
    from ai_trader.research.xbwb.arms import _third_friday

    assert _third_friday(2027, 3) == date(2027, 3, 19)
    assert _third_friday(2026, 1) == date(2026, 1, 16)
