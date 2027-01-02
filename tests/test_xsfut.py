"""Offline tests for the XSFUT programme's common layer (synthetic data only; no lake, no engine)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.xsfut import common as C


def test_cum_level_window_and_cover():
    Z = np.ones((60, 2))
    Z[10, 1] = np.nan
    L = C.cum_level(Z, 52, 4)
    assert np.isnan(L[50, 0])                       # fewer than 52 weeks of history
    assert L[51, 0] == pytest.approx(48 / np.sqrt(48))   # weeks 0 .. 47
    assert L[51, 1] == pytest.approx(47 / np.sqrt(47))   # one missing week inside the window
    Z2 = np.full((60, 1), np.nan)
    Z2[:20] = 1.0
    assert np.isnan(C.cum_level(Z2, 52, 4)[55, 0])  # coverage below 39 of 48


def test_cum_level_uses_only_past_weeks():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(80, 3))
    L = C.cum_level(Z, 52, 4)
    Z2 = Z.copy()
    Z2[60:] = 99.0                                  # weeks 60+ changed
    L2 = C.cum_level(Z2, 52, 4)
    assert np.allclose(L[:64], L2[:64], equal_nan=True)   # w = 63 uses weeks 12 .. 59


def test_ranks_scaled_and_min_class():
    Lv = np.array([[1.0, 2.0, 3.0, 5.0, 4.0], [1.0, np.nan, 3.0, 2.0, 1.0]])
    live = np.ones_like(Lv, bool)
    grp = np.array(["a", "a", "a", "b", "b"])
    X = C.ranks(Lv, live, grp)
    assert np.allclose(X[0, :3], [-0.5, 0.0, 0.5])
    assert np.isnan(X[0, 3:]).all()                 # class b has 2 < MIN_CLASS
    assert np.isnan(X[1]).all()                     # class a has 2 ranked in row 1
    X2 = C.ranks(Lv, live, grp, min_n=2)
    assert np.allclose(X2[0, 3:], [0.5, -0.5])


def test_fe_b_equals_dummy_ols():
    rng = np.random.default_rng(1)
    W, K = 30, 6
    grp = np.array(["a"] * 3 + ["b"] * 3)
    X = rng.normal(size=(W, K))
    Y = 0.3 * X + rng.normal(size=(W, K)) + rng.normal(size=(W, 1)) * 5
    Y[3, 2] = np.nan
    rows = np.ones(W, bool)
    b = C.fe_b(X, Y, rows, grp)
    # explicit OLS with (week, class) dummies
    rr, cc = np.nonzero(np.isfinite(Y))
    cell = pd.factorize(pd.Series([f"{r}|{grp[c]}" for r, c in zip(rr, cc)]))[0]
    D = np.zeros((len(rr), cell.max() + 1))
    D[np.arange(len(rr)), cell] = 1
    A = np.column_stack([X[rr, cc], D])
    coef = np.linalg.lstsq(A, Y[rr, cc], rcond=None)[0]
    assert b == pytest.approx(coef[0], abs=1e-10)


def test_perm_within_keeps_each_row_class_multiset():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 7))
    X[rng.random(X.shape) < 0.2] = np.nan
    grp = np.array(list("aaabbbb"))
    Xp = C.perm_within(X, grp, rng)
    assert (np.isfinite(Xp) == np.isfinite(X)).all()
    for w in range(20):
        for g in "ab":
            m = grp == g
            assert np.allclose(np.sort(X[w, m][np.isfinite(X[w, m])]), np.sort(Xp[w, m][np.isfinite(Xp[w, m])]))


def test_sleeve_weights_legs_and_classes():
    Lv = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 3.0]])
    live = np.ones_like(Lv, bool)
    ann = np.ones_like(Lv)
    grp = np.array(["a"] * 6 + ["b"] * 3)
    Wt = C.sleeve_weights(Lv, live, grp, ann)
    # class a: n 6, leg 2 -> +-1/4; class b: n 3, leg 1 -> +-1/2; two classes -> / 2
    assert np.allclose(Wt[0, :6], [-0.125, -0.125, 0, 0, 0.125, 0.125])
    assert np.allclose(Wt[0, 6:], [-0.25, 0, 0.25])
    assert Wt.sum() == pytest.approx(0.0)


def test_rules():
    assert C.xs_rule(0.05, 0.03, (-0.02, 0.02), (-0.01, 0.01)) == "supports"
    assert C.xs_rule(0.05, 0.005, (-0.02, 0.02), (-0.01, 0.01)) == "inconclusive"
    assert C.xs_rule(-0.05, -0.001, (-0.02, 0.02), (-0.01, 0.01)) == "contradicts"
    assert C.xs_rule(-0.05, 0.001, (-0.02, 0.02), (-0.01, 0.01)) == "inconclusive"
    L = {c: (-0.3, 0.3) for c in C.SCELLS}
    S = {"ISS": 0.5, "E05": 0.1, "P1": -0.2, "P2": 0.0, "P3": 0.4, "HO": 0.0, "ISS_X08": 0.5}
    assert C.sleeve_rule(S, L) == "supports"
    S["P1"] = -0.31
    assert C.sleeve_rule(S, L) == "inconclusive"
    S["ISS"] = -0.4
    assert C.sleeve_rule(S, L) == "contradicts"


def test_week_boot_centred_and_market_boot_finite():
    rng = np.random.default_rng(3)
    W, K = 200, 9
    grp = np.array(["a"] * 4 + ["b"] * 5)
    X = rng.normal(size=(W, K))
    Y = 0.1 * X + rng.normal(size=(W, K))
    rows = np.ones(W, bool)
    wb = C.week_boot(X, Y, rows, grp, 300, rng)
    mb = C.market_boot(X, Y, rows, grp, 300, rng)
    assert abs(np.median(wb)) < 0.02 and np.isfinite(mb).all()
    assert abs(np.median(mb)) < 0.03


def test_guard_refuses_lake(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
