"""Offline tests for CLUSTR (synthetic data only)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.clustr import common as C


def test_pooled_delta_and_influence_sum_zero():
    S = np.array([[3.0, 10, 2.0, 20], [4.0, 10, 1.0, 20], [5.0, 10, 3.0, 20]])
    d, u = C.pooled_delta(S)
    assert abs(d - (12 / 30 - 6 / 60)) < 1e-12
    assert abs(u.sum()) < 1e-12


def test_diff_stat_identical_partitions_is_zero_and_inconclusive():
    rng = np.random.default_rng(0)
    S = np.column_stack([rng.normal(3, 1, 20), np.full(20, 10.0), rng.normal(2, 1, 20), np.full(20, 20.0)])
    st = C.diff_stat(S, S, 2)
    assert st["verdict"] == "inconclusive"
    assert st.get("D") == 0.0


def test_diff_stat_supports_and_contradicts():
    rng = np.random.default_rng(1)
    T = 24
    A = np.column_stack([rng.normal(5, 0.1, T), np.full(T, 10.0), rng.normal(2, 0.1, T), np.full(T, 20.0)])
    B = np.column_stack([rng.normal(3, 0.1, T), np.full(T, 10.0), rng.normal(2, 0.1, T), np.full(T, 20.0)])
    assert C.diff_stat(A, B, 2)["verdict"] == "supports"
    assert C.diff_stat(B, A, 2)["verdict"] == "contradicts"


def test_nw_lrv_white_noise_close_to_variance():
    x = np.random.default_rng(2).normal(size=20000)
    assert abs(C.nw_lrv(x, 2) - 1.0) < 0.05


def test_cut_tree_recovers_blocks():
    rng = np.random.default_rng(3)
    T, k, m = 600, 3, 5
    F = rng.normal(size=(T, k))
    X = np.repeat(F, m, axis=1) * 0.8 + rng.normal(size=(T, k * m)) * 0.6
    c = np.corrcoef(X.T)
    lab = C.cut_tree(c, 3, "average")
    truth = np.repeat(np.arange(k), m)
    assert C.ari(lab, truth) > 0.99
    assert C.ari(C.cut_tree(c, 3, "ward"), truth) > 0.99


def test_cut_tree_handles_nan_and_small_n():
    c = np.array([[1, np.nan], [np.nan, 1.0]])
    assert len(C.cut_tree(c, 12)) == 2


def test_holm_and_sidak():
    h = C.holm({"a": 0.01, "b": 0.04})
    assert abs(h["a"] - 0.02) < 1e-12 and abs(h["b"] - 0.04) < 1e-12
    assert abs(C.sidak(0.01, 2) - (1 - 0.99 ** 2)) < 1e-12


def test_era_verdicts():
    assert C.era_verdicts({"E2": "supports", "E3": "supports"}, ("E2", "E3")) == "supports"
    assert C.era_verdicts({"E2": "supports", "E3": "contradicts"}, ("E2", "E3")) == "contradicts"
    assert C.era_verdicts({"E2": "supports", "E3": "inconclusive"}, ("E2", "E3")) == "inconclusive"


def test_month_origins_fit_window():
    from ai_trader.research.clustr import crypto as K

    o = K.month_origins("E2")
    assert len(o) == 18 and o[0] == C.ms(2023, 1, 1) and o[-1] == C.ms(2024, 6, 1)
    assert len(K.month_origins("HO")) == 5


def test_futures_quarters_and_eras():
    from ai_trader.research.clustr import fut as F

    q = F.quarters(2016)
    assert str(q[3][1].date()) == "2017-01-01"
    assert F.era_of(2015.75) == "F1" and F.era_of(2016.0) == "F2" and F.era_of(2026.25) == "F2" and F.era_of(2026.5) == "HO"
    assert len(C.FUT_CLASS) == 25 and len(set(C.FUT_CLASS.values())) == C.K_FUT


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_cut_matched_hits_budget():
    rng = np.random.default_rng(4)
    T, k, m = 600, 4, 6
    F = rng.normal(size=(T, k))
    X = np.repeat(F, m, axis=1) * 0.7 + rng.normal(size=(T, k * m))
    c = np.corrcoef(X.T)
    lab, kk = C.cut_matched(c, 4 * 15, "average")
    assert C.within_pairs(lab) == 60 and kk == 4
    assert C.ari(lab, np.repeat(np.arange(k), m)) > 0.9
    assert C.within_pairs(["a", "a", "b", "b", "b", "c"]) == 4
