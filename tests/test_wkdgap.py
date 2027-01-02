"""Offline tests for WKDGAP (synthetic data only; no option file, lake or network access)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research.wkdgap import common as C
from ai_trader.research.wkdgap import stats as S


def test_guard_refuses_outside_output_dir(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_windows_back_forward_and_cut():
    n = 40
    r = np.arange(n, dtype=float)[None, :]
    ho = np.array([i >= 30 for i in range(n)])
    xb, xf = S.windows(r, ho, win=3, minw=3)
    assert np.isnan(xb[0, 2]) and xb[0, 3] == pytest.approx(1.0)          # mean of 0, 1, 2
    assert xf[0, 3] == pytest.approx(5.0)                                  # mean of 4, 5, 6
    assert np.isnan(xf[0, 27])                                             # IS window may not cross into HO
    assert xf[0, 26] == pytest.approx(28.0)
    assert xb[0, 31] == pytest.approx(29.0)                                # trailing window may reach back across the cut


def test_windows_min_count_with_nans():
    r = np.array([[1.0, np.nan, np.nan, 4.0, 5.0, 6.0, 7.0]])
    xb, _ = S.windows(r, np.zeros(7, bool), win=3, minw=2)
    assert np.isnan(xb[0, 4]) and xb[0, 5] == pytest.approx(4.5)


def test_ols_D_recovers_planted_coefficients():
    rng = np.random.default_rng(0)
    n = 300
    xb, xf = rng.standard_normal(n), rng.standard_normal(n)
    y = 0.2 + 0.8 * xb + 0.3 * xf + 0.01 * rng.standard_normal(n)
    o = S.ols_D(y[None, :], xb[None, :], xf[None, :], np.ones(n, bool))
    assert o["b_back"][0] == pytest.approx(0.8, abs=0.01) and o["b_fwd"][0] == pytest.approx(0.3, abs=0.01)
    assert o["D"][0] == pytest.approx(0.5, abs=0.02)


def test_aaft_keeps_values_and_mask():
    rng = np.random.default_rng(1)
    x = rng.standard_t(3, 120)
    x[[5, 50]] = np.nan
    s = S.aaft(x, 10, rng)
    assert np.isnan(s[:, [5, 50]]).all()
    fin = np.isfinite(x)
    assert s.shape == (10, 120)
    assert np.isfinite(s[:, fin]).all()


def test_learn_null_centred_on_independent_series():
    rng = np.random.default_rng(2)
    n = 200
    y = np.cumsum(rng.standard_normal(n)) * 0.05
    r = np.cumsum(rng.standard_normal(n)) * 0.05
    ln = S.learn_null(y, r, np.zeros(n, bool), np.ones(n, bool), 200, rng)
    for lo, hi in ln["families"].values():
        assert lo < 0 < hi
    assert ln["lo"] <= min(v[0] for v in ln["families"].values())


def test_gap_rule_logic():
    lines = {s: {"lo": -0.2, "hi": 0.2} for s in C.GAP_SEGS}
    n = {s: 50 for s in C.GAP_SEGS}
    pooled = {"lo": -0.1, "hi": 0.1}
    assert S.gap_rule({s: -0.15 for s in C.GAP_SEGS}, n, lines, -0.15, pooled)["pass"]
    assert not S.gap_rule({"E1": -0.5, "E2": -0.2, "E3": 0.25}, n, lines, -0.15, pooled)["pass"]   # a period above its q95
    assert S.gap_rule({s: 0.15 for s in C.GAP_SEGS}, n, lines, 0.15, pooled)["contra"]


def test_ho_lines_wider_than_cell_lines():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(20) * 0.7
    a = S.cell_lines(x, np.random.default_rng(4), None)
    b = S.ho_lines(x, np.random.default_rng(4), None)
    assert b["lo"] < a["lo"] and b["hi"] > a["hi"]


def test_anchors_fri_drop_release_days_and_mon_drop_holidays():
    fri = date(2025, 3, 7)
    mon = date(2025, 2, 17)
    b = {"hol": {mon}, "rel": {fri}}
    fa = [d for d, _ in S.anchors("fri", b, date(2025, 3, 1), date(2025, 3, 31))]
    ma = [d for d, _ in S.anchors("mon", b, date(2025, 2, 1), date(2025, 2, 28))]
    assert fri not in fa and fri + timedelta(days=7) in fa
    assert mon not in ma and mon + timedelta(days=7) in ma
    for d, s in S.anchors("sun", b, date(2025, 3, 1), date(2025, 3, 31)):
        assert d.weekday() == 6 and s == d - timedelta(days=1)


def test_one_break_finds_step():
    x = np.r_[np.zeros(60), -np.ones(60)] + 0.01 * np.random.default_rng(5).standard_normal(120)
    bk = S.one_break(x)
    assert 58 <= bk["index"] <= 62 and bk["mean_after"] < bk["mean_before"]


def test_world_rule_size_small_on_null_worlds():
    rng = np.random.default_rng(6)
    worlds = {s: rng.standard_normal((200, 60)) * 0.8 for s in C.GAP_SEGS}
    r = S.world_rule(worlds, None, rng, reps=200)
    assert r["pass"] <= 0.08 and r["contra"] <= 0.08
