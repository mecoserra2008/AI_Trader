"""Offline tests for HLAUD (synthetic panels only; no data file is read)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.hlaud import common as C


def _panel(T=2600, N=30, seed=0, mu=None, start="2000-01-01"):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, N)) * 0.01
    if mu is not None:
        X = X + mu
    for j in range(N):
        X[: (j * 7) % 200, j] = np.nan
    d = pd.date_range(start, periods=T, freq="D")
    return C.Panel(X, d, [f"s{j}" for j in range(N)], np.array(["A"] * (N // 2) + ["B"] * (N - N // 2), dtype=object), 365.0, 1.0)


def test_ew_at_matches_bruteforce():
    P = _panel(T=400, N=3)
    pos = np.array([150, 399])
    got = C.ew_at(P.X, 60.0, pos)
    lam = 0.5 ** (1 / 60)
    for k, p in enumerate(pos):
        for j in range(3):
            x = P.X[: p + 1, j]
            ok = np.isfinite(x)
            w = lam ** (p - np.arange(p + 1))
            assert got[k, j] == pytest.approx((w[ok] * x[ok]).sum() / w[ok].sum(), rel=1e-9)
    full = C.ew_at(P.X, math.inf, pos)
    assert full[1, 0] == pytest.approx(np.nanmean(P.X[:400, 0]), rel=1e-12)


def test_forecasts_point_in_time():
    P = _panel()
    pos = np.array([1500])
    f0 = C.forecasts(P, pos)
    X2 = P.X.copy()
    X2[1501:] = X2[1501:] * 5 + 1.0
    f1 = C.forecasts(C.world_panel(P, X2), pos)
    assert np.allclose(np.nan_to_num(f0, nan=7.0), np.nan_to_num(f1, nan=7.0), atol=0, rtol=0)


def test_targets_sharpe():
    P = _panel(T=500, N=2)
    pos = np.array([100])
    qend = np.array([190])
    y, ok = C.targets(P, pos, qend, np.array([90]))
    x = P.X[101:191, 0]
    assert ok[0, 0]
    assert y[0, 0] == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(365), rel=1e-9)


def test_walk_k_purged():
    od = pd.date_range("2010-01-31", periods=30, freq="ME")
    tend = od + pd.Timedelta(days=90)
    H, O, N = 2, len(od), 4
    F = np.ones((H, O, N))
    Y = np.zeros((O, N))
    Y[-5:] = 100.0            # the last origins' targets must never reach an origin that precedes their completion
    E = np.ones((O, N), bool)
    K, nc = C.walk_k(F, Y, E, od, tend, min_orig=3)
    for o in range(O):
        done = tend <= od[o]
        if nc[o] >= 3:
            assert nc[o] == done.sum()
            assert K[0, o] == pytest.approx(Y[done].mean())
    assert np.isnan(K[0, 0])


def test_nulls_centred_and_rule():
    rng = np.random.default_rng(1)
    sd_o = rng.standard_normal(200)
    n_o = np.full(200, 10)
    f3 = C.swap_F3(sd_o, n_o, 4000, rng)
    assert abs(f3.mean()) < 0.01
    f2 = C.boot_F2(sd_o, n_o, 2000, rng)
    assert abs(np.median(f2)) < 0.02
    assert C.verdict(1.0, 0.1, -0.5, 0.5) == "supports"
    assert C.verdict(1.0, -0.1, -0.5, 0.5) == "inconclusive"
    assert C.verdict(-1.0, 0.1, -0.5, 0.5) == "contradicts"


def test_planted_worlds_direction():
    """Constant means -> full memory beats 180 d (dL > 0); AR(1) means with a 60-day half-life -> 180 d beats full memory."""
    P = _panel(T=3650, N=40, seed=3)
    P.X = np.where(np.isfinite(P.X), P.X, np.nan)
    rng = np.random.default_rng(5)
    fm = pd.Timestamp("2004-01-31")
    dc = np.mean([C.run_world(P, C.planted(P, rng, "const", 2.0), rng, 50, first_month=fm)["dL"] for _ in range(3)])
    da = np.mean([C.run_world(P, C.planted(P, rng, "ar", 3.0), rng, 50, first_month=fm)["dL"] for _ in range(3)])
    assert dc > 0 > da


def test_guard_refuses_lake_and_biases(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "biases" / "state.json")


def test_date_units_us_to_ns():
    d = pd.DatetimeIndex(np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[us]"))
    P = C.Panel(np.zeros((2, 1)), d, ["a"], np.array(["A"], dtype=object), 365.0, 1.0)
    assert str(P.rend.dtype) == "datetime64[ns]"
    assert P.rend.searchsorted(pd.Timestamp("2020-01-02")) == 1
