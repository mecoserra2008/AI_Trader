"""Offline tests for FUTPC (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.futpc import common as C


def _panel(W=260, N=12, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((W, 2))
    L = rng.standard_normal((N, 2))
    Z = f @ L.T + 0.7 * rng.standard_normal((W, N))
    Z[:30, 0] = np.nan
    dates = pd.date_range("2000-01-07", periods=W, freq="W-FRI")
    return Z, dates


def test_refit_weeks_month_boundaries():
    _, d = _panel()
    rw = C.refit_weeks(d)
    assert rw.min() >= C.WIN - 1
    assert all(d[w + 1].month != d[w].month for w in rw)


def test_schedule_orthonormal_and_live():
    Z, d = _panel()
    s = C.pc_schedule(Z, d, k=3)
    assert len(s) > 0
    for r in s:
        V = r["V"]
        assert np.allclose(V.T @ V, np.eye(3), atol=1e-10)
        dead = np.setdiff1d(np.arange(Z.shape[1]), r["live"])
        assert np.all(V[dead] == 0)
    assert 0 not in s[0]["live"]


def test_statistic_sign_invariant():
    Z, d = _panel()
    from ai_trader.research.futhz import common as FH

    T = FH.target(Z)
    s = C.pc_schedule(Z, d, k=3)
    X1, Y1, _ = C.factor_xy(Z, T, s)
    fl = [r["V"] * np.array([-1.0, 1.0, -1.0])[None, :] for r in s]
    X2, Y2, _ = C.factor_xy(Z, T, s, fl)
    assert np.nanmax(np.abs(X1 * Y1 - X2 * Y2)) < 1e-12


def test_regressor_point_in_time():
    Z, d = _panel()
    from ai_trader.research.futhz import common as FH

    s = C.pc_schedule(Z, d, k=3)
    T = FH.target(Z)
    X1, _, _ = C.factor_xy(Z, T, s)
    Z2 = Z.copy()
    Z2[200:] += 5.0                                    # a future change must not alter regressors before week 200
    s2 = C.pc_schedule(Z2, d, k=3)
    X2, _, _ = C.factor_xy(Z2, FH.target(Z2), s2)
    assert np.array_equal(np.nan_to_num(X1[:, :200]), np.nan_to_num(X2[:, :200]))


def test_slopes_match_ols():
    rng = np.random.default_rng(3)
    x = np.sign(rng.standard_normal((1, 300, 2)))
    y = 0.2 * x + rng.standard_normal((1, 300, 2)) + 1.0
    b, n = C.series_b(x, y, np.ones(300, bool))
    for j in range(2):
        ref = np.polyfit(x[0, :, j], y[0, :, j], 1)[0]
        assert abs(b[0, j] - ref) < 1e-10


def test_haar_frames_orthonormal():
    Z, d = _panel()
    s = C.pc_schedule(Z, d, k=3)
    fr = C.haar_frames(s, Z.shape[1], 4, np.random.default_rng(0), k=3)
    sp = C.spec_frames(s, Z.shape[1], 4, np.random.default_rng(1), k=3)
    for U in (fr[0], sp[0]):
        for b in range(4):
            assert np.allclose(U[b].T @ U[b], np.eye(3), atol=1e-10)


def test_verdict_rules():
    lines = {c: (-0.1, 0.1) for c in ("IS", "P1", "P2", "P3")}
    assert C.pctsm_verdict({"IS": 0.2, "P1": 0.2, "P2": 0.2, "P3": 0.0}, lines)["verdict"] == "supports"
    assert C.pctsm_verdict({"IS": 0.2, "P1": 0.2, "P2": 0.0, "P3": 0.0}, lines)["verdict"] == "inconclusive"
    assert C.pctsm_verdict({"IS": -0.2, "P1": 0.0, "P2": 0.0, "P3": 0.0}, lines)["verdict"] == "contradicts"
    assert C.pctrend_verdict({"IS": 0.5, "P1": 0.0, "P2": 0.0, "P3": 0.0}, lines)["verdict"] == "supports"
    assert C.pctrend_verdict({"IS": 0.5, "P1": 0.0, "P2": -0.2, "P3": 0.0}, lines)["verdict"] == "inconclusive"


def test_forecast_window_scaling():
    rng = np.random.default_rng(5)
    Dw = np.cumsum(rng.standard_normal((900, 3)), axis=0)
    U = np.eye(3)[None, :, :1]
    F = C.forecast_window(Dw, U)
    assert np.all(np.abs(F[np.isfinite(F)]) <= 20.0)
    assert np.isnan(F[0, 0, 0]) and np.isfinite(F[0, -1, 0])


def test_modules_import():
    from ai_trader.research.futpc import later, premise, run  # noqa: F401

    assert later.READ_FROM == pd.Timestamp("2028-01-15")
    assert run.N_FR == 500 and premise.N_SHIFT == 500
