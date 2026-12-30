"""CRYSTATE offline tests (no lake, no data files)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.xcoup import stats as S


def test_era_delta_and_pooled_weights():
    up = np.array([1, 1, 0, 0, 1, 0], bool)
    dn = np.array([0, 0, 1, 0, 0, 1], bool)
    hi = np.array([1, 1, 1, 0, 0, 0], bool)
    dl, nh, nl = S.era_delta(up, dn, hi)
    assert (nh, nl) == (3, 3) and abs(dl - (1 / 3 - 0.0)) < 1e-12
    # second era with a larger contrast and different weight
    up2, dn2, hi2 = np.array([1, 0], bool), np.array([0, 1], bool), np.array([1, 0], bool)
    p = S.pooled_delta([(up, dn, hi), (up2, dn2, hi2)])
    w1, w2 = 9 / 6, 1 / 2
    assert abs(p - (w1 * (1 / 3) + w2 * 2.0) / (w1 + w2)) < 1e-12


def test_one_state_era_carries_no_weight():
    up, dn = np.array([1, 0], bool), np.array([0, 1], bool)
    assert np.isnan(S.era_delta(up, dn, np.array([1, 1], bool))[0])
    assert S.pooled_delta([(up, dn, np.array([1, 1], bool)), (up, dn, np.array([1, 0], bool))]) == 2.0


def test_boot_delta_centres_on_estimate():
    rng = np.random.default_rng(3)
    n = 80
    up = rng.random(n) < 0.35
    dn = ~up & (rng.random(n) < 0.2)
    hi = rng.random(n) < 0.5
    ep = np.arange(n) // 2
    bt = S.boot_delta([(up, dn, hi, ep)], 20000, 1)
    assert abs(np.nanmean(bt) - S.pooled_delta([(up, dn, hi)])) < 0.02


def test_state_shift_null_ignores_flagged_days():
    n = 300
    f = np.zeros(n, bool)
    f[::20] = True
    excl = np.zeros(n, bool)
    excl[3::20] = True
    up = np.zeros(n, bool)
    dn = np.zeros(n, bool)
    up[excl] = True                        # only excluded days carry outcomes
    hi = np.arange(n) % 2 == 0
    nul = S.state_shift_null([(f, excl, up, dn, hi)], n_grid=50)
    assert np.all(nul[np.isfinite(nul)] == 0.0)


def test_state_rule():
    assert S.state_rule(0.3, 0.05, 0.5, 0.15) == (True, False)
    assert S.state_rule(0.1, 0.05, 0.5, 0.15) == (False, False)
    assert S.state_rule(-0.4, -0.6, -0.1, 0.15) == (False, True)
