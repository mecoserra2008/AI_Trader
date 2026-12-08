"""VOLS study helpers (H-VOLS-1..4): causality of the direct HAR, grid accounting, Black-76, Driscoll-Kraay OLS."""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research import vols_study as V


def test_har_direct_is_causal():
    rng = np.random.default_rng(0)
    rv = np.exp(rng.normal(-8, 0.5, 600))
    f = V.har_direct(rv, 30)
    g = rv.copy()
    g[400:] *= 50.0                       # change the future only
    f2 = V.har_direct(g, 30)
    assert np.allclose(f[:400], f2[:400], equal_nan=True)
    assert np.isfinite(f[300])


def test_b76_parity_and_delta():
    c, p, d = V.b76(100.0, 100.0, 0.5, 7 / 365)
    assert abs((c - p) - 0.0) < 1e-9
    assert 0.5 < d < 0.52
    c2, p2, _ = V.b76(100.0, 90.0, 0.5, 0.0)
    assert c2 == 10.0 and p2 == 0.0


def test_grid_day_round_trip_and_flat():
    o0, delta = 100.0, 0.01
    up = o0 * math.exp(1.5 * delta)
    closes = np.array([up, o0] + [o0] * 22)
    pnl, fills = V.grid_day(o0, closes, delta, [])
    # sold 1 unit at +delta, bought it back at +delta: gross 0, two maker fees
    assert fills == 2
    assert abs(pnl + 2 * V.MAKER * math.exp(delta)) < 1e-9
    pnl0, f0 = V.grid_day(o0, np.full(24, o0), delta, [])
    assert pnl0 == 0.0 and f0 == 0


def test_grid_day_trend_loses():
    o0, delta = 100.0, 0.01
    closes = o0 * np.exp(np.linspace(0.002, 0.08, 24))   # steady rally through all levels
    pnl, fills = V.grid_day(o0, closes, delta, [])
    assert fills == V.GRID_LEVELS and pnl < 0


def test_dk_ols_recovers_mean_difference():
    rng = np.random.default_rng(1)
    n = 2000
    G = (rng.random(n) < 0.3).astype(float)
    y = 0.5 + 1.0 * G + rng.normal(0, 1, n)
    r = V.dk_ols(y, np.column_stack([np.ones(n), G]), np.arange(n), 5)
    b, t = V.lin_t(r, np.array([0.0, 1.0]))
    assert abs(b - 1.0) < 0.15 and t > 8


def test_holm_monotone():
    h = V.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == 0.03 and h["c"] == 0.06 and h["b"] == 0.06
