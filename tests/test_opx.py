import math

import numpy as np

from ai_trader.research.opx_study import holm, nw_mean, sign_flip_p, t_one_sided
from ai_trader.research.opx_surface import b76, fit_smile, forward_from_inverse_trade, implied_vol, svi_total_var


def test_implied_vol_roundtrip():
    F, K, tau = 50_000.0, np.array([45_000.0, 50_000.0, 56_000.0]), 7 / 365
    sig = np.array([0.62, 0.55, 0.58])
    cp = np.array([-1, 1, 1])
    p = b76(F, K, tau, sig, cp)[0]
    assert np.allclose(implied_vol(p, F, K, tau, cp), sig, atol=1e-6)


def test_forward_from_inverse_trade():
    S, F, K, tau, sig = 50_000.0, 50_100.0, 52_000.0, 7 / 365, 0.5
    p_btc = b76(F, K, tau, sig, 1)[0] / F
    assert abs(float(forward_from_inverse_trade(np.array([p_btc]), sig, K, tau, 1, S)[0]) - F) < 1.0


def test_svi_fit_recovers_smile():
    tau = 5 / 365
    p = (0.55 ** 2 * tau, 0.08, -0.3, 0.0, 0.05)
    x = np.linspace(-2.5, 2.5, 15)
    iv = np.sqrt(svi_total_var(p, x * math.sqrt(tau)) / tau)
    sm = fit_smile(x, iv, np.full(len(x), 5), tau)
    assert sm is not None and sm.kind == "svi"
    assert np.max(np.abs(sm.sig_x(x) - iv)) < 2e-3


def test_stats_helpers():
    x = np.array([0.01, 0.02, -0.005, 0.015, 0.012])
    r = t_one_sided(x)
    assert r["p"] < 0.05 and r["lo95"] < r["mean"] < r["hi95"]
    assert sign_flip_p(np.array([1.0, 1.0, 1.0])) == 1 / 8
    assert nw_mean(np.ones(20) + np.random.default_rng(0).normal(0, 0.1, 20), 3)["t"] > 5
    h = holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert math.isclose(h["a"], 0.03) and math.isclose(h["b"], 0.08) and h["c"] == 0.5
