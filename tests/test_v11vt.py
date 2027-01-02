"""V11VT offline tests (synthetic; no data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research.v11vt import common as C


def _days(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2010-01-04", periods=n)


def test_vr_is_one_for_iid_and_above_one_for_positive_autocorrelation():
    rng = np.random.default_rng(1)
    idx = _days(20000)
    x = rng.standard_normal(20000)
    st = C.week_starts(idx)
    assert abs(C.vr_mat(x[None, :], st)[0] - 1.0) < 0.06
    y = x.copy()
    y[1:] += 0.4 * x[:-1]
    assert C.vr_mat(y[None, :], st)[0] > 1.3
    z = x.copy()
    z[1:] -= 0.4 * x[:-1]
    assert C.vr_mat(z[None, :], st)[0] < 0.8


def test_vr_blocks_and_holiday_weeks():
    idx = _days(50).delete([3, 17])
    st = C.week_starts(idx)
    assert st[0] == 0 and np.all(np.diff(st) > 0)
    x = np.arange(len(idx), dtype=float) % 3 - 1
    assert np.isfinite(C.vr_mat(x[None, :], st, 2)[0])
    s = pd.Series(np.random.default_rng(2).standard_normal(len(idx)), index=idx)
    assert abs(C.vr_series(s) - C.vr_mat(s.to_numpy()[None, :], st)[0]) < 1e-12


def test_boot_centred_on_one():
    rng = np.random.default_rng(3)
    idx = _days(3000)
    s = pd.Series(rng.standard_normal(3000), index=idx)
    s.iloc[1:] += 0.3 * s.iloc[:-1].to_numpy()
    b = C.boot_vr_centred(s, 300, rng)
    assert abs(np.median(b) - 1.0) < 0.15


def test_aaft_keeps_marginal_and_spectrum_roughly():
    rng = np.random.default_rng(4)
    x = rng.standard_t(4, 4000)
    x[1:] += 0.5 * x[:-1]
    S = C.aaft_rows(x, 20, rng)
    assert np.allclose(np.sort(S, axis=1), np.sort(x)[None, :])
    ac = lambda v: np.corrcoef(v[1:], v[:-1])[0, 1]  # noqa: E731
    assert abs(np.mean([ac(s) for s in S]) - ac(x)) < 0.08


def test_shift_map_and_held_pairs():
    m = C.shift_map(10, np.arange(3, 10), 2)
    assert list(m[:3]) == [0, 1, 2] and sorted(m[3:]) == list(range(3, 10)) and m[3] == 5
    rows = np.array([4, 9])
    wp = np.array([[0.5], [np.nan]])
    fb = np.full((12, 1), 0.1)
    hp = C.held_pairs(12, rows, wp, fb)
    assert hp[:4, 0].tolist() == [0.1] * 4 and hp[4:9, 0].tolist() == [0.5] * 5 and hp[9:, 0].tolist() == [0.1] * 3


def test_qlike_minimised_at_truth_and_nw_t():
    rv = np.full(100, 2.0)
    assert C.qlike(np.full(100, 2.0), rv).sum() == 0.0
    assert (C.qlike(np.full(100, 1.5), rv) > 0).all() and (C.qlike(np.full(100, 2.5), rv) > 0).all()
    rng = np.random.default_rng(5)
    assert abs(C.nw_t(rng.standard_normal(2000))) < 4
    assert C.nw_t(rng.standard_normal(2000) + 0.5) > 5


def test_cvar5_and_lo_mackinlay():
    w = np.arange(-10, 90, dtype=float)
    assert C.cvar5_loss(w) == 8.0
    rng = np.random.default_rng(6)
    x = rng.standard_normal(5000)
    assert abs(C.lo_mackinlay_z(x)) < 3.5
    y = x.copy()
    y[1:] += 0.5 * x[:-1]
    assert C.lo_mackinlay_z(y) > 5


def test_guard_refuses_lake(tmp_path):
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
