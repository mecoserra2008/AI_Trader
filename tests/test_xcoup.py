"""XCOUP offline tests (no lake, no data files)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_trader.research.xcoup import common as C
from ai_trader.research.xcoup import data as D
from ai_trader.research.xcoup import later as LT
from ai_trader.research.xcoup import stats as S


def test_signed_one_and_two_sided():
    z = np.array([-2.0, -1.5, -1.4, 0.0, 1.5, 2.2])
    s, ex = D.signed(z, -1)
    assert s.tolist() == [1, 1, 0, 0, 0, 0] and ex.tolist() == [False, False, False, False, True, True]
    s, ex = D.signed(z, +1)
    assert s.tolist() == [0, 0, 0, 0, 1, 1] and ex.tolist() == [True, True, False, False, False, False]
    s, ex = D.signed(z, 0)
    assert s.tolist() == [-1, -1, 0, 0, 1, 1] and not ex.any()


def test_score_directions():
    zb = np.array([-1.2, 1.1, 0.3, -0.2])
    # crypto falls (c = -1) on a one-sided shock: a = zb <= -1, b = zb >= +1
    a, b = S.score_ab(zb, np.ones(4), -1)
    assert a.tolist() == [True, False, False, False] and b.tolist() == [False, True, False, False]
    assert S.d_of(zb, np.ones(4), -1) == 0.0
    # gold (c = +1): matched tail = zb s >= 1
    a, b = S.score_ab(np.array([1.2, 1.2, -1.5]), np.array([1, -1, -1]), +1)
    assert a.tolist() == [True, False, True] and b.tolist() == [False, True, False]


def test_shift_null_uses_ordinary_days_only():
    n = 300
    s = np.zeros(n, np.int64)
    s[::25] = 1
    ex = np.zeros(n, bool)
    ex[7::25] = True
    zb = np.zeros(n)
    zb[ex] = -3.0                          # excluded days are all crypto down days
    nul = S.shift_null(zb, s, ex, -1)
    assert len(nul) > 0 and np.all(nul == 0.0)


def test_rule_needs_all_three():
    assert S.rule(0.2, 0.05, 0.3, 0.1) == (True, False)
    assert S.rule(0.2, -0.01, 0.3, 0.1) == (False, False)
    assert S.rule(0.08, 0.01, 0.3, 0.1) == (False, False)
    assert S.rule(-0.3, -0.5, -0.05, 0.1) == (False, True)


def test_x_verdicts():
    ok = {"pass": True, "contra": False}
    no = {"pass": False, "contra": False}
    bad = {"pass": False, "contra": True}
    cells = {"E1": no, "E2": no, "E3": no, "HO": ok}
    assert S.x_verdicts(cells, ok) == ("supports", "supports")
    assert S.x_verdicts({**cells, "E2": bad}, ok) == ("contradicts", "inconclusive")
    assert S.x_verdicts(cells, bad) == ("contradicts", "inconclusive")
    assert S.x_verdicts({**cells, "HO": no}, no) == ("inconclusive", "inconclusive")


def test_cell_counts_and_null():
    rng = np.random.default_rng(0)
    n = 400
    days = [f"2019-{1 + i // 31 % 12:02d}-{1 + i % 28:02d}" for i in range(n)]
    days = sorted(set(days))
    n = len(days)
    zb = rng.standard_normal(n)
    s = (rng.random(n) < 0.08).astype(np.int64)
    ex = np.zeros(n, bool)
    c = S.cell(days, zb, s, ex, -1, 1, B=500)
    assert c["n_shock"] == int(s.sum()) and c["null_n"] > 0
    assert abs(c["D"] - (np.sum(zb[s == 1] <= -1) - np.sum(zb[s == 1] >= 1)) / s.sum()) < 1e-12


def test_corr_prev_is_strictly_trailing():
    x = np.arange(70, dtype=float)
    y = x.copy()
    y[65] = 1e6                            # a later shock never changes earlier states
    c = D.corr_prev(x, y, 60)
    assert np.isnan(c[59]) and abs(c[60] - 1.0) < 1e-12 and abs(c[65] - 1.0) < 1e-12 and c[66] < 0.9


def test_guard_refuses_other_dirs(tmp_path: Path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_later_reads_refuse_early():
    with pytest.raises(SystemExit):
        LT.read_x("MEC-RATESHOCK-CRY", as_of="2027-06-01")
    with pytest.raises(SystemExit):
        LT.read_state(as_of="2028-01-09")


def test_spec_excludes_spy():
    assert all(sp["sym"].upper() not in C.EXCLUDED for sp in C.SPEC.values())
    with pytest.raises(ValueError):
        D.fut_frame("SPY")


def test_contradiction_is_against_the_null_median():
    # ub90 below 0 but above a negative no-link baseline: not a contradiction
    assert S.rule(-0.05, -0.15, -0.01, 0.07, -0.03) == (False, False)
    assert S.rule(-0.10, -0.20, -0.04, 0.07, -0.03) == (False, True)
    assert S.state_rule(-0.1, -0.3, -0.01, 0.15, -0.02) == (False, False)
