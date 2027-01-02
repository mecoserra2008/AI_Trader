"""Offline tests for TFFDIV (pure functions; no data files read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.tffdiv import common as C
from ai_trader.research.tffdiv import data as D
from ai_trader.research.tffdiv import stats as S


def test_period_of_purges_and_segments():
    assert C.period_of("2010-01-04", "2010-02-01") == "P1"
    assert C.period_of("2019-01-07", "2019-02-04") == "P2"
    assert C.period_of("2026-06-01", "2026-06-29") == "P3"
    assert C.period_of("2026-06-15", "2026-07-14") is None          # exit after the cut: purged
    assert C.period_of("2026-07-06", "2026-08-03") == "HO"
    assert C.period_of("2026-12-01", "2026-12-29") is None          # exit after the last clean row
    assert C.period_of("2009-06-01", "2009-06-29") is None


def test_guard_refuses_raw_and_lake():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "raw" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_zroll_and_reset():
    x = np.r_[np.zeros(60), np.ones(60)] + np.random.default_rng(0).normal(0, 0.01, 120)
    z = D.zroll(x, 156, 52)
    assert np.isnan(z[50]) and np.isfinite(z[51])
    zr = D.zroll_reset(x, [60], 156, 52)
    assert np.all(np.isnan(zr[60:111])) and np.isfinite(zr[111])
    assert abs(zr[111]) < 5


def test_decile_pos_uses_trailing_window_only():
    s = np.arange(100, dtype=float)
    p = D.decile_pos(s, 156, 52, 0.10)
    assert np.all(p[:51] == 0) and np.all(p[51:] == 1)       # a rising series is always at its trailing top
    p2 = D.decile_pos(-s, 156, 52, 0.10)
    assert np.all(p2[51:] == -1)
    s3 = s.copy()
    s3[80:] = 1e6                                             # the future never changes an earlier position
    assert np.array_equal(D.decile_pos(s3)[:80], D.decile_pos(s)[:80])


def test_ewma_sigma_and_cost():
    r = np.r_[np.full(70, 0.01)]
    s = D.ewma_sigma(r, 0.97, 60)
    assert np.isnan(s[58]) and abs(s[69] - 0.01) < 1e-12
    c = D.cost_vol(C.NQF, 20000.0, 20, 0.01)
    assert 0 < c < 0.002


def test_trades_entry_after_release_and_roll_zero():
    ds = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(200)]
    px = np.exp(np.cumsum(np.full(200, 0.001))) * 1000
    r = np.r_[np.nan, np.diff(np.log(px))]
    roll = np.zeros(200, bool)
    roll[110] = True
    Dd = {"ds": np.array(ds), "px": px, "r": r, "roll": roll, "sig": np.full(200, 0.01), "fut": C.NQF}
    t = pd.DataFrame({"report": [date(2020, 4, 7)], "release": [date(2020, 4, 10)]})
    p = D.trades(t, np.array([1.0]), Dd, 4)
    assert p.entry[0] == "2020-04-11"
    e = ds.index("2020-04-11")
    expect = (20 - (1 if e + 1 <= 110 <= e + 20 else 0)) * 0.001 / (0.01 * np.sqrt(20))
    assert abs(p.y[0] - expect) < 1e-9
    assert abs(p.net[0] - (p.y[0] - p.cost[0])) < 1e-12


def test_cell_and_verdicts():
    rng = np.random.default_rng(1)
    pos = rng.choice([-1.0, 0.0, 1.0], size=600)
    net = np.where(pos != 0, 0.5 + rng.normal(0, 0.1, 600), 0.0)
    seg = np.array(["P1"] * 300 + ["P2"] * 200 + ["P3"] * 100)
    lines = {k: {"pass": 0.2, "contra": -0.2} for k in ("pooled", "P1", "P2", "P3")}
    cl = S.cells(net, pos, seg, lines)
    assert S.is_verdict(cl) == "supports"
    cl2 = S.cells(-net, pos, seg, lines)
    assert S.is_verdict(cl2) == "contradicts"
    assert S.ho_verdict("supports", {"m": 0.5, "n": 10, "pass": True}) == "supports"
    assert S.ho_verdict("inconclusive", {"m": 0.5, "n": 10, "pass": True}) == "inconclusive"
    assert S.ho_verdict("inconclusive", {"m": -0.5, "n": 3, "contra": True}) == "inconclusive"


def test_aaft_joint_keeps_marginals():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.cumsum(rng.normal(size=300)), rng.normal(size=300)])
    Y = S.aaft_joint(X, rng)
    assert np.allclose(np.sort(Y[:, 0]), np.sort(X[:, 0])) and np.allclose(np.sort(Y[:, 1]), np.sort(X[:, 1]))


def test_shift13_and_p_cal():
    o = S.shift13(300, 1000, np.random.default_rng(0), 52)
    assert len(o) and np.all(o % 13 == 0) and o.min() >= 52 and o.max() <= 248
    assert S.p_cal(1.0, [0.0] * 99) == 0.01


def test_persistent_steps_and_roll_week():
    reps = [date(2015, 1, 6) + timedelta(days=7 * i) for i in range(80)]
    x = np.r_[np.zeros(40), np.full(40, 0.3)]
    t = pd.DataFrame({"report": reps, "W": x})
    st = D.persistent_steps(t, "W")
    assert len(st) == 1 and st[0]["step"] and st[0]["report"] == reps[40]
    y = x.copy()
    y[45:] = 0.0                                            # reverts: not a reporting step
    st2 = D.persistent_steps(pd.DataFrame({"report": reps, "W": y}), "W")
    assert not any(s["step"] for s in st2)
    rw = D.roll_week([date(2015, 3, 17), date(2015, 4, 28)])   # 2015-03-20 is a third Friday
    assert rw.tolist() == [True, False]
