"""Offline tests for DEADZ (synthetic arrays only; no data files)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.deadz import common as C


def test_trail_mu_point_in_time():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(400, 3))
    mu = C.trail_mu(Z)
    Z2 = Z.copy()
    Z2[300:] += 100.0
    mu2 = C.trail_mu(Z2)
    assert np.allclose(mu[:301], mu2[:301], equal_nan=True)      # row 300 uses rows <= 299 only
    assert not np.allclose(mu[301], mu2[301])
    assert np.isnan(mu[:52]).all() and np.isfinite(mu[52]).all()


def test_m_stat_bin_edges():
    S = np.array([[1.0, -2.0, 0.0, 5.0, 4.999, np.nan]])
    Y = np.array([[0.5, 0.5, 9.0, 9.0, -1.0, 9.0]])
    m = np.array([True])
    # included: 1.0 (+0.5), -2.0 (-0.5), 4.999 (-1.0); excluded: S == 0, |S| = 5, NaN
    assert abs(C.m_stat(S, Y, m) - (0.5 - 0.5 - 1.0) / 3) < 1e-12
    assert np.isnan(C.m_stat(S, Y, np.array([False])))


def test_planted_dead_zone_shifts_m():
    rng = np.random.default_rng(1)
    S = rng.uniform(-20, 20, size=(300, 8))
    Z = np.zeros_like(S)
    Zp = C.planted_Z(Z, S, c=0.02)
    m = np.ones(300, bool)
    assert abs(C.m_stat(S, Zp, m) + 0.02) < 1e-12
    Zl = C.planted_Z(Z, np.where(rng.random(S.shape) < 0.1, np.nan, S), c=0.0, b_lin=0.004)
    assert np.isfinite(Zl).all()                                    # the target is never set to NaN


def test_rule_and_lines():
    assert C.rule(-0.1, -0.05, 0.05) == "supports"
    assert C.rule(-0.01, -0.05, 0.05) == "inconclusive"
    assert C.rule(0.1, -0.05, 0.05) == "contradicts"
    assert C.rule(float("nan"), -0.05, 0.05) == "inconclusive"
    fams = {"a": np.linspace(-1, 1, 101), "b": np.linspace(0, 4, 101)}
    lo, hi, per = C.lines_sets(fams, q_lo=0.05, q_hi=0.95)
    assert abs(lo - (-1.8)) < 1e-9 and abs(hi - 3.8) < 1e-9          # b raw gives hi 3.8; b centred gives lo -1.8
    assert set(per) == {"a_raw", "a_cen", "b_raw", "b_cen"}


def test_shift_common_live_keeps_dead_rows():
    rng = np.random.default_rng(2)
    S = np.full((200, 4), np.nan)
    S[50:] = rng.normal(size=(150, 4))
    out = C.shift_common_live(S, rng, min_lag=10)
    assert np.isnan(out[:50]).all()
    assert np.isfinite(out[50:]).all()
    assert sorted(out[50:, 0]) == sorted(S[50:, 0])


def test_masks_and_random_flatten():
    rng = np.random.default_rng(3)
    T, K = 300, 5
    SIG = rng.uniform(-20, 20, size=(T, K))
    SIG[:30, 0] = np.nan
    rows = np.zeros(T, bool)
    rows[100:250] = True
    mk = C.dz_mask(SIG, rows)
    assert not mk[~rows].any()
    assert (np.abs(SIG[mk]) < 5).all()
    flat = C.flatten(SIG, mk)
    assert (flat[mk] == 0).all() and np.array_equal(flat[~mk], SIG[~mk], equal_nan=True)
    rm = C.rand_mask(mk, SIG, rows, rng)
    assert (rm.sum(axis=0) == mk.sum(axis=0)).all()                  # matched per-market flattened count
    assert not rm[~rows].any()
    g = np.where(np.arange(T) < 175, 1, 2)
    rg = C.rand_mask(mk, SIG, rows, rng, groups=g)
    for gg in (1, 2):
        sel = rows & (g == gg)
        assert (rg[sel].sum(axis=0) == mk[sel].sum(axis=0)).all()


def test_pair_boot_centred_and_weekly():
    rng = np.random.default_rng(4)
    u = rng.normal(0.002, 0.02, 200)
    v = u + rng.normal(0, 0.005, 200)
    bt = C.pair_boot_dsr(u, v, 500, rng)
    assert abs(np.median(bt)) < 0.2
    idx = pd.bdate_range("2027-01-04", periods=20)
    s = pd.Series(0.01, index=idx)
    w = C.weekly(s)
    assert len(w) == 4 and abs(w.iloc[0] - (1.01 ** 5 - 1)) < 1e-12


def test_traded_and_gross_risk():
    N = np.array([[0.0], [2.0], [2.0], [-1.0]])
    sg = np.array([[1.0], [1.0], [2.0], [2.0]])
    rows = np.array([True, True, True, True])
    assert C.traded_risk(N, sg, rows) == 2.0 + 0.0 + 6.0
    assert C.gross_risk(N, sg, rows) == 0 + 2 + 4 + 2
    sel = np.array([[False], [False], [False], [True]])
    assert C.traded_risk(N, sg, rows, sel=sel) == 6.0


def test_risk_matched_removes_same_mass():
    rng = np.random.default_rng(5)
    T, K = 300, 4
    SIG = rng.uniform(-20, 20, size=(T, K))
    rows = np.zeros(T, bool)
    rows[50:280] = True
    mk = C.dz_mask(SIG, rows)
    rm = C.rand_mask(mk, SIG, rows, rng)
    out = C.risk_matched(SIG, rm, mk, rows)
    removed = np.abs(SIG - out).sum(axis=0)
    real = np.where(mk, np.abs(SIG), 0).sum(axis=0)
    assert np.allclose(removed, real)
    assert np.array_equal(out[~rm], SIG[~rm])
    assert (np.sign(out[rm]) == np.sign(SIG[rm])).all()


def test_later_refuses_early():
    import pytest

    from ai_trader.research.deadz import later as LT

    with pytest.raises(SystemExit):
        LT.read("2027-06-01")
