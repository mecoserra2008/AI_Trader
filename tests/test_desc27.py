"""DESC27 pure helpers: Kaplan-Meier median, the class decomposition identity, SCALE's EWMA sigma."""

import numpy as np

from ai_trader.research.desc27 import common as C


def test_km_median_no_censoring_matches_sample_median():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert C.km_median(t, np.ones(5, bool)) == 3.0


def test_km_median_censoring_moves_it_later():
    t = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e = np.array([True, False, False, True, True, True])
    assert C.km_median(t, e) == 5.0          # S: 5/6 at 1, x 2/3 at 4 (0.556), x 1/2 at 5
    assert np.isnan(C.km_median(t, np.zeros(6, bool)))


def test_decompose_identity_and_pure_class_signal():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(50, 6)), rng.normal(size=(50, 6))
    X[3, 2] = np.nan
    cls = np.array(["a", "a", "a", "b", "b", "b"])
    d = C.decompose(X, Y, cls)
    m = np.isfinite(X) & np.isfinite(Y)
    assert np.allclose(d["total"], np.where(m, X * Y, 0).sum(1))
    assert np.allclose(d["total"], d["allm"] + d["between"] + d["within"])
    # X and Y constant within class: no within-class component
    Xc = np.repeat(rng.normal(size=(50, 2)), 3, axis=1)
    Yc = np.repeat(rng.normal(size=(50, 2)), 3, axis=1)
    assert np.allclose(C.decompose(Xc, Yc, cls)["within"], 0)


def test_ewma_sigma_seed_and_recursion():
    r = np.r_[np.full(20, 0.01), 0.02]
    s = C.ewma_sigma(r)
    assert np.isnan(s[18]) and np.isclose(s[19], 0.01)
    assert np.isclose(s[20], np.sqrt(0.94 * 1e-4 + 0.06 * 4e-4))
