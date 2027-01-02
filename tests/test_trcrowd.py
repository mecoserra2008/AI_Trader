"""Offline tests for TRCROWD's pure functions (no data files)."""

import numpy as np
import pandas as pd

from ai_trader.research.trcrowd import common as C


def _world(W=400, K=6, g=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = np.sign(rng.standard_normal((W, K)))
    Z = rng.standard_normal((W, K)) * 1.2
    crowd = C.crowd_flags(Z, X, 1.5)
    Y = 0.05 * X + rng.standard_normal((W, K)) + g * X * crowd
    Y[-1] = np.nan
    return X, Y, Z, crowd


def test_crowd_flags_side_and_threshold():
    X = np.array([[1.0, -1.0, 1.0, np.nan]])
    Z = np.array([[1.6, -2.0, -1.7, 2.0]])
    f = C.crowd_flags(Z, X, 1.5)
    assert f.tolist() == [[True, True, False, False]]


def test_d_recovers_planted_gap():
    X, Y, Z, crowd = _world(W=3000, g=-0.3, seed=1)
    use = C.usable_rows(Z, X, Y)
    Xc, Xu = C.split(X, use, crowd)
    D, bc, bu = C.d_stat(Xc, Xu, Y, np.ones(len(X), bool))
    assert abs(D + 0.3) < 0.08


def test_shift_z_keeps_each_market_distribution():
    rng = np.random.default_rng(2)
    Z = rng.standard_normal((300, 3))
    Z[:20, 1] = np.nan
    S = C.shift_z(Z, rng)
    for k in range(3):
        assert np.allclose(np.sort(Z[np.isfinite(Z[:, k]), k]), np.sort(S[np.isfinite(S[:, k]), k]))
    assert np.isnan(S[:20, 1]).all()


def test_cap_signal_halves_only_crowded_same_side():
    SIG = np.array([[5.0, -5.0, 5.0, np.nan, 0.0]])
    Z = np.array([[2.0, -1.6, -2.0, 2.0, 2.0]])
    s, f = C.cap_signal(SIG, Z)
    assert f.tolist() == [[True, True, False, False, False]]
    assert s[0, 0] == 2.5 and s[0, 1] == -2.5 and s[0, 2] == 5.0 and np.isnan(s[0, 3]) and s[0, 4] == 0.0


def test_run_age_days_resets_on_flip_and_nan():
    d = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
    X = np.array([[1.0], [1.0], [-1.0], [-1.0], [np.nan], [-1.0]])
    a = C.run_age_days(X, d)[:, 0]
    assert a[0] == 0 and a[1] == 7 and a[2] == 0 and a[3] == 7 and np.isnan(a[4]) and a[5] == 0


def test_rule_and_lines():
    fams = {"a": np.linspace(-1, 1, 201), "b": np.linspace(-2, 2, 201) + 5.0}
    lo, hi, _ = C.lines_rule(fams, {"b"})
    assert lo < -1.7 and hi > 1.8
    assert C.rule(-3.0, -0.1, (lo, hi)) == "supports"
    assert C.rule(-3.0, 0.1, (lo, hi)) == "inconclusive"
    assert C.rule(3.0, -0.1, (lo, hi)) == "contradicts"


def test_week_boot_centred():
    X, Y, Z, crowd = _world(W=300, seed=3)
    use = C.usable_rows(Z, X, Y)
    Xc, Xu = C.split(X, use, crowd)
    rows = np.ones(len(X), bool)
    b = C.week_boot_d(Xc, Xu, Y, rows, 200, np.random.default_rng(4))
    m = C.market_boot_d(Xc, Xu, Y, rows, 200, np.random.default_rng(5))
    assert abs(np.nanmedian(b)) < 0.1 and abs(np.nanmedian(m)) < 0.2 and b.shape == (200,)


def test_es5_positive_loss():
    x = np.r_[-np.ones(5) * 0.1, np.zeros(95)]
    assert abs(C.es5(x) - 0.1) < 1e-12


def test_d_int_recovers_gap_and_boots():
    X, Y, Z, crowd = _world(W=3000, g=-0.3, seed=6)
    use = C.usable_rows(Z, X, Y)
    rows = np.ones(len(X), bool)
    assert abs(C.d_int(X, Y, use, crowd, rows) + 0.3) < 0.08
    b = C.week_boot_dint(X, Y, use, crowd, rows, 100, np.random.default_rng(7))
    m = C.market_boot_dint(X, Y, use, crowd, rows, 100, np.random.default_rng(8))
    assert b.shape == (100,) and m.shape == (100,) and abs(np.nanmedian(b)) < 0.05
