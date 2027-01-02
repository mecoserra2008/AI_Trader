"""V11CAP offline tests (synthetic; no data)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from ai_trader.research.v11cap import common as C


def _uni(T=6, K=8, dead=()):
    u = np.ones((T, K), bool)
    for t, k in dead:
        u[t, k] = False
    return u


def test_cap_weights_binds_and_spreads_pro_rata():
    uni = _uni()
    mem = np.zeros(8, bool)
    mem[:3] = True                                   # 3 / 8 = 0.375 > 0.15
    W = C.cap_weights(uni, mem, 0.15)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert np.allclose(W[:, mem].sum(axis=1), 0.15)
    others = W[:, ~mem]
    assert np.allclose(others, others[:, :1])       # pro rata over equal 1/n budgets = equal
    assert np.allclose(others.sum(axis=1), 0.85)


def test_cap_weights_not_binding_and_dead_markets():
    uni = _uni(dead=[(0, 0), (0, 1), (2, 5)])
    mem = np.zeros(8, bool)
    mem[:2] = True
    W = C.cap_weights(uni, mem, 0.30)              # 2 / 8 = 0.25 <= 0.30: unchanged
    n = uni.sum(axis=1)
    assert np.allclose(W, np.where(uni, 1.0 / n[:, None], 0.0))
    W2 = C.cap_weights(uni, mem, 0.10)
    assert np.allclose(W2[0, :2], 0.0) and np.allclose(W2[0].sum(), 1.0)   # no live member on row 0: 1/n over the rest
    assert np.allclose(W2[1:, :2].sum(axis=1), 0.10)
    assert np.all(W2[~uni] == 0.0)


def test_cap_weights_all_members_keeps_one_over_n():
    uni = _uni(T=2, K=3)
    W = C.cap_weights(uni, np.ones(3, bool), 0.15)
    assert np.allclose(W, 1.0 / 3)


def test_idm_formula_on_synthetic_pairs():
    K = 4
    iu, ju = np.triu_indices(K, 1)
    T = 3
    rho = 0.5
    pre = SimpleNamespace(iu=iu, ju=ju, corr=np.full((T, len(iu)), rho))
    uni = np.ones((T, K), bool)
    M = np.ones((T, K), np.int32)
    W = np.full((T, K), 0.25)
    idm = C.idm_of(pre, M, uni, W)
    wcw = K * 0.25 ** 2 + 2 * len(iu) * 0.25 ** 2 * rho
    assert np.allclose(idm, min(4.0, 1 / np.sqrt(wcw)))
    idm0 = C.idm_of(pre, M, uni, W, np.zeros((T, len(iu))))
    assert np.allclose(idm0, 2.0)


def test_placebo_draws_have_the_right_size_and_stay_in_the_pool():
    rng = np.random.default_rng(0)
    pool = np.array([3, 4, 5, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22])
    R = np.corrcoef(rng.standard_normal((len(pool), 200)))
    for _ in range(50):
        a = C.draw_rcap(pool, 10, 25, rng)
        b = C.draw_rclus(pool, R, 10, 25, rng)
        assert a.sum() == 10 and b.sum() == 10
        assert set(np.flatnonzero(a)) <= set(pool) and set(np.flatnonzero(b)) <= set(pool)


def test_cell_masks_are_calendar_bounded():
    idx = pd.bdate_range("2009-12-28", "2027-01-05")
    m = C.cell_mask(idx, "IS")
    assert idx[m][0] >= C.IS0 and idx[m][-1] <= C.IS1
    ho = idx[C.cell_mask(idx, "HO", pd.Timestamp("2026-12-22"))]
    assert ho[0] == pd.Timestamp("2026-07-01") and ho[-1] == pd.Timestamp("2026-12-22")
    assert sum(C.cell_mask(idx, p).sum() for p in C.PERIODS) == m.sum()


def test_guard_refuses_outside_paths(tmp_path):
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
