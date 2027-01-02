"""Offline tests for MLFILT's pure pieces (no data files are read)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.mlfilt import common as C

DAY = C.DAY


def test_pct_rank_per_day():
    T = np.array([[1.0, np.nan], [3.0, 2.0], [2.0, 1.0], [np.nan, 3.0]])
    P = C.pct_rank(T)
    assert np.allclose(P[:3, 0], [0.5 / 3, 2.5 / 3, 1.5 / 3])
    assert np.isnan(P[3, 0]) and np.isnan(P[0, 1])
    assert np.allclose(P[1:, 1], [1.5 / 3, 0.5 / 3, 2.5 / 3])


def test_beta_at_recovers_slope_and_uses_only_past_hours():
    rng = np.random.default_rng(0)
    rb = rng.normal(0, 0.01, 2000)
    r = 1.7 * rb + rng.normal(0, 0.001, 2000)
    r[1500:] = -5 * rb[1500:]                      # the future must not matter
    assert abs(C.beta_at(r, rb, 1500) - 1.7) < 0.02
    r2 = r.copy()
    r2[:1500 - 100] = np.nan
    assert np.isnan(C.beta_at(r2, rb, 1500))       # fewer than 240 paired hours


def test_young_flag_needs_a_listing_inside_the_window():
    e = np.array([C.GRID_START + 100 * DAY, C.GRID_START + 100 * DAY, C.GRID_START + 300 * DAY])
    first = np.array([C.GRID_START, C.GRID_START + 10 * DAY, C.GRID_START + 10 * DAY])
    assert C.young_flag(e, first).tolist() == [False, True, False]


def test_month_helpers():
    t = np.array([C.ms(2025, 1, 31, 23), C.ms(2025, 2, 1)])
    m = C.month_id(t)
    assert m[1] == m[0] + 1
    assert C.month_start_ms(int(m[1])) == C.ms(2025, 2, 1)


def test_train_mask_purges_and_embargoes():
    o = C.ms(2025, 6, 1)
    entry = np.array([o - 40 * DAY, o - 40 * DAY, o - 10 * DAY, o - 40 * DAY])
    exit_ = np.array([o - 1, o + 1, o - 1, o - 5 * DAY])
    closed = np.array([True, True, True, False])
    assert C.train_mask(entry, exit_, closed, o).tolist() == [True, False, False, False]


def _toy(n=3000, seed=1, signal=True):
    rng = np.random.default_rng(seed)
    entry = np.sort(rng.integers(C.ms(2025, 1, 1), C.ms(2026, 1, 1), n)).astype(np.int64)
    exit_ = entry + rng.integers(1, 20, n) * DAY
    closed = np.ones(n, bool)
    X = rng.normal(size=(n, 3))
    R = (0.8 * X[:, 0] if signal else 0.0) + rng.standard_t(3, n)
    return X, R, entry, exit_, closed


def test_origins_and_walk_keep_only_test_months_and_no_label_leaks():
    X, R, entry, exit_, closed = _toy()
    orgs = C.origins(entry, exit_, closed, C.ms(2026, 1, 1), min_train=500)
    assert orgs and all(C.train_mask(entry, exit_, closed, o).sum() >= 500 for o in orgs[:1])
    w = C.walk(X, R, entry, exit_, closed, orgs, keep_info=True)
    assert not w["kept"][entry < orgs[0]].any() and w["tested"][entry >= orgs[0]].all()
    for r in w["info"]:
        assert 0.3 < r["keep_share"] < 0.7
    # with a planted signal the kept trades earn more than all
    t = w["tested"]
    assert R[t & w["kept"]].mean() > R[t].mean()


def test_walk_ignores_future_labels():
    X, R, entry, exit_, closed = _toy(signal=True)
    orgs = C.origins(entry, exit_, closed, C.ms(2026, 1, 1), min_train=500)
    w1 = C.walk(X, R, entry, exit_, closed, orgs)
    R2 = R.copy()
    R2[entry >= orgs[-1]] *= -1                    # changing the last test month's outcomes cannot change any kept decision
    w2 = C.walk(X, R2, entry, exit_, closed, orgs)
    assert np.array_equal(w1["kept"], w2["kept"])


def test_standardise_uses_training_stats_only():
    a = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]])
    b = np.array([[100.0, np.nan]])
    sa, sb = C.standardise(a, b)
    assert np.allclose(sa.mean(0), 0) and np.isclose(sb[0, 1], 0.0)   # NaN imputed with the training median (3.0 -> z 0)
    assert np.isclose(sb[0, 0], (100 - 3) / np.std([1, 3, 5]))


def test_dstat_matches_direct_means_and_centring_zeroes_it():
    rng = np.random.default_rng(3)
    y = rng.normal(size=400)
    kept = rng.random(400) < 0.5
    blk = np.arange(400) // 40
    st = C.dstat(y, kept, np.ones(400, bool), blk)
    assert np.isclose(st["D"], y[kept].mean() - y.mean()) and st["se"] > 0
    yc = C.centre_kept(y, kept)
    assert abs(C.dstat(yc, kept, np.ones(400, bool), blk)["D"]) < 1e-12
    bb = C.blockboot(y, kept, blk, rng, 200, 1.0)
    assert abs(np.nanmean(bb["D"])) < 0.05 and np.all(np.isfinite(bb["t"]))


def test_lines_and_power():
    tn = {"a": np.linspace(-2, 2, 1001), "b": np.linspace(-3, 1, 1001)}
    L = C.lines(tn)
    assert np.isclose(L["hi"], 1.8) and np.isclose(L["lo"], -2.8)
    D = np.zeros(1000)
    se = np.ones(1000) * 0.01
    assert C.power(D, se, 2.0, 0.05) == 1.0 and C.power(D, se, 2.0, 0.01) == 0.0


def test_vif_flags_collinear_columns():
    rng = np.random.default_rng(4)
    x = rng.normal(size=500)
    X = np.c_[x, x + 1e-3 * rng.normal(size=500), rng.normal(size=500)]
    v = C.vif(X)
    assert v[0] > 100 and v[2] < 1.5


def test_guard_refuses_outside_paths(tmp_path):
    import pytest

    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
