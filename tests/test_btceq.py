"""Offline tests for BTCEQ (no data files read)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.btceq import common as C
from ai_trader.research.btceq import data as D
from ai_trader.research.btceq import later as LT
from ai_trader.research.btceq import stats as S


def test_sessions():
    s = D.session_of(np.array([9, 10, 15, 16, 17, 18, 23, 0, 8]))
    assert s.tolist() == ["open", "cash", "cash", "post", "other", "glob", "glob", "glob", "glob"]


def test_beta_from_moments_equals_polyfit():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    y = 0.4 * x + rng.standard_normal(500) + 0.2
    di = np.repeat(np.arange(50), 10)
    M = S.moments(di, 50, x, y, np.ones(500, bool))
    assert abs(float(S.beta_of(M.sum(0))) - np.polyfit(x, y, 1)[0]) < 1e-10


def test_diff_cell_detects_planted_difference_and_rule():
    rng = np.random.default_rng(2)
    nd, h = 300, 20
    di = np.repeat(np.arange(nd), h)
    cash = np.tile(np.r_[np.ones(6, bool), np.zeros(14, bool)], nd)
    x = rng.standard_normal(nd * h)
    y = (0.2 + 0.3 * cash) * x + rng.standard_normal(nd * h)
    W = S.counts(nd, 500, 3)
    c = S.diff_cell(di, nd, x, y, cash, ~cash, W)
    assert c["diff"] > 0.15 and c["lb90"] > 0
    assert S.rule(c, 1.9, -1.9) == (True, False)
    c2 = dict(c, diff=-c["diff"], lb90=-c["ub90"], ub90=-c["lb90"])
    assert S.rule(c2, 1.9, -1.9) == (False, True)


def test_b0_cancels_in_diff():
    rng = np.random.default_rng(4)
    nd = 100
    di = np.repeat(np.arange(nd), 10)
    cash = np.tile(np.r_[np.ones(4, bool), np.zeros(6, bool)], nd)
    x, e = rng.standard_normal(nd * 10), rng.standard_normal(nd * 10)
    W = S.counts(nd, 50, 5)
    a = S.diff_cell(di, nd, x, e, cash, ~cash, W)["diff"]
    b = S.diff_cell(di, nd, x, 0.3 * x + e, cash, ~cash, W)["diff"]
    assert abs(a - b) < 1e-10


def test_shift_lookup_wraps():
    zt = np.arange(0, 10 * C.DAY, C.H1, dtype=np.int64)
    zv = np.arange(len(zt), dtype=float)
    t = np.array([C.DAY, 5 * C.DAY], dtype=np.int64)
    out = S.shift_lookup(t, zt, zv, 2, 0, 10 * C.DAY)
    assert out[0] == zv[np.searchsorted(zt, 9 * C.DAY)] and out[1] == zv[np.searchsorted(zt, 3 * C.DAY)]


def test_trailing_sd_window():
    t0 = D._t0_ms("2025-03-04")
    t = np.arange(t0 - 40 * C.DAY, t0 + 5 * C.DAY, C.H1, dtype=np.int64)
    r = np.where(t < t0 - 30 * C.DAY, 100.0, np.where(t >= t0, 100.0, np.where((t // C.H1) % 2 == 0, 1.0, -1.0)))
    sd = D.trailing_sd(t, r, ["2025-03-04"], 200)["2025-03-04"]
    assert abs(sd - 1.0) < 0.01


def test_fisher_and_corr_rule():
    lb, ub = S.fisher(0.5, 253, 1.0)
    se = 1 / math.sqrt(250)
    assert abs(lb - math.tanh(math.atanh(0.5) - 1.6448536269514722 * se)) < 1e-12 and ub > 0.5
    assert S.corr_rule(0.6, 250, 0.237, 1.76)[0] == "supports"
    assert S.corr_rule(0.0, 250, 0.237, 1.76)[0] == "contradicts"
    assert S.corr_rule(0.3, 250, 0.237, 1.76)[0] == "inconclusive"


def test_guard_and_later_refusals(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(SystemExit):
        LT.read_corr(force_date="2027-12-31")
    with pytest.raises(SystemExit):
        LT.read_ushrs(force_date="2027-07-11")


def test_excluded():
    with pytest.raises(ValueError):
        D.cotx_close("SPY")
