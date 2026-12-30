"""Offline tests for FUNDTOT (no data files): the total fit, the ratio-of-sums bootstrap and band rule, the rolling and
expanding per-side windows, the rolling term's statistic, the verdict rules and the later read's date refusal."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.fundtot import common as C


def _world(rng, phi, n=3000):
    s = rng.choice([-1.0, 1.0], n)
    last = s * np.exp(rng.normal(np.log(5e-4), 0.5, n))
    mu = s * np.abs(last) * rng.uniform(0.05, 0.3, n)
    iv = np.full(n, 8.0)
    e = C.cost(last, mu, iv, 24.0, phi)
    real = s * e * np.exp(rng.normal(-0.125, 0.5, n))      # mean-one multiplicative noise: totals calibrated at phi
    return real, last, mu, iv


def test_cost_matches_desk_decay_cost():
    from ai_trader.desk.xs import decay_cost

    last, mu, iv = np.array([3e-4, -2e-4, 1e-4]), np.array([1e-4, -5e-5, 2e-4]), np.array([8.0, 4.0, 1.0])
    for p in (0.2, 0.4, 0.85):
        want = np.sign(last) * np.array([decay_cost(a, b, c, 24.0, p) for a, b, c in zip(last, mu, iv, strict=True)])
        assert np.allclose(C.cost(last, mu, iv, 24.0, p), want, rtol=1e-12, atol=0)


def test_total_fit_recovers_phi_and_flags_edges():
    rng = np.random.default_rng(1)
    for true in (0.3, 0.6, 0.85):
        f = C.total_fit(*_world(rng, true))
        assert abs(f["phi"] - true) <= 0.04 and f["edge"] is False
    real, last, mu, iv = _world(rng, 0.6)
    f = C.total_fit(real * 50, last, mu, iv)                 # totals far above any grid cost: the fit hits the top end
    assert f["edge"] is True and f["phi"] == 0.99
    assert C.total_fit(real[:10], last[:10], mu[:10], iv[:10])["phi"] is None


def test_ratio_boot_equals_concatenated_draws():
    rng = np.random.default_rng(2)
    a, b = rng.lognormal(0, 1, 40), rng.lognormal(0, 1, 40)
    g = rng.integers(0, 7, 40)
    L = C.ratio_boot(a, b, g, B=10, seed=5)
    _, inv = np.unique(g, return_inverse=True)
    r = np.random.default_rng(5)
    for k in range(10):
        pick = r.integers(0, inv.max() + 1, inv.max() + 1)
        idx = np.concatenate([np.flatnonzero(inv == c) for c in pick])
        assert abs(L[k] - math.log(a[idx].sum() / b[idx].sum())) < 1e-12


def test_band_rule_pass_and_contradict():
    rng = np.random.default_rng(3)
    n = 4000
    den = rng.lognormal(0, 0.5, n)
    num = den * rng.lognormal(-0.02, 0.2, n)
    g1, g2 = rng.integers(0, 400, n), rng.integers(0, 120, n)
    d, s = C.band_test(num, den, g1, B=300, seed=1), C.band_test(num, den, g2, B=300, seed=2)
    p = C.total_part(d, s, False)
    assert p["pass"] and not p["contra"]
    assert not C.total_part(d, s, True)["pass"]                  # a grid-end phi cannot support
    d2, s2 = C.band_test(num * 2, den, g1, B=300, seed=1), C.band_test(num * 2, den, g2, B=300, seed=2)
    p2 = C.total_part(d2, s2, False)
    assert p2["contra"] and p2["side"] == "above" and not p2["pass"]
    few = C.band_test(num[:10], den[:10], g1[:10], B=50)
    assert C.total_part(few, few, False) == {"pass": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None, "side": None, "L": few["L"]}


def test_side_windows_match_brute_force():
    rng = np.random.default_rng(4)
    n = 300
    side = rng.choice([1, -1], n)
    en = np.sort(rng.integers(0, 900, n)) * C.DAY
    ex = en + rng.integers(1, 40, n) * C.DAY
    F = rng.normal(0, 1, n)
    for days in (365, None):
        got, cnt = C.side_windows(side, en, ex, F, days, min_n=5)
        for i in range(n):
            m = (side == side[i]) & (ex <= en[i])
            if days is not None:
                m &= ex > en[i] - days * C.DAY
            if m.sum() >= 5:
                assert abs(got[i] - F[m].mean()) < 1e-12 and cnt[i] == m.sum()
            else:
                assert np.isnan(got[i])


def test_roll_segment_detects_a_drift_and_a_constant_mean():
    rng = np.random.default_rng(6)
    n = 3000
    week = np.sort(rng.integers(0, 150, n))
    truth = 0.10 - 0.0006 * week
    F = truth + rng.normal(0, 0.05, n)
    r = C.roll_segment(F, truth + 0.002, np.full(n, truth.mean() + 0.02), week, seed=1, B=300)
    assert r["pass"] and r["mean_d"] > 0
    flat = np.full(n, 0.04)
    F2 = 0.04 + rng.normal(0, 0.05, n)
    r2 = C.roll_segment(F2, flat * 2, flat, week, seed=2, B=300)
    assert not r2["pass"] and r2["contra"]                         # ratio 0.5 below 0.67 and rolling worse


def test_verdict_rules():
    assert C.std_verdict(True, False, True, False) == ("supports", "supports", "supports")
    assert C.std_verdict(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.std_verdict(True, False, False, True) == ("supports", "contradicts", "contradicts")
    ok, bad, none = {"pass": True, "contra": False}, {"pass": False, "contra": True}, {"pass": False, "contra": False}
    assert C.roll_verdict(ok, ok, ok) == ("supports", "supports", "supports")
    assert C.roll_verdict(ok, none, ok)[0] == "inconclusive"
    assert C.roll_verdict(ok, bad, ok)[0] == "contradicts"


def test_power_band_monotone():
    assert C.power_band(0.0, 0.03) > C.power_band(0.15, 0.03) > C.power_band(0.3, 0.03)
    assert C.power_band(0.0, 0.2) == 0.0
    assert C.power_contra(0.6, 0.05) > 0.99


def test_later_refuses_before_read_date():
    from ai_trader.research.fundtot import later as L

    with pytest.raises(SystemExit):
        L.total_l(now_ms=C.ms(2027, 6, 30))


def test_guard_refuses_outside_output_dir(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
