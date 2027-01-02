"""Offline tests for TFFNQ (pure functions; no data files read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.tffnq import common as C
from ai_trader.research.tffnq import data as D
from ai_trader.research.tffnq import stats as S


def test_period_of_and_lag():
    assert C.period_of("2018-09-10") == "P1"
    assert C.period_of("2021-01-08") == "P2"
    assert C.period_of("2024-06-28") == "P3"
    assert C.period_of("2026-06-26") == "P4"
    assert C.period_of("2026-07-03") == "HO"
    assert C.period_of("2026-12-22") is None
    assert C.nw_lag(359) == 13 and C.nw_lag(25) == 8 and C.nw_lag(2) == 1


def test_guard_refuses_raw_and_lake(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "raw" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_rolling_beta_matches_direct():
    rng = np.random.default_rng(0)
    n = 200
    zb = rng.standard_normal(n)
    za = 0.4 * zb + rng.standard_normal(n)
    za[17] = np.nan
    Dd = {"za": za, "zb": zb, "ra": za, "rb": zb}
    b = D.rolling_beta(Dd, n=63, nmin=50)
    i = 120
    w = slice(i - 62, i + 1)
    f = np.isfinite(za[w])
    direct = np.polyfit(zb[w][f], za[w][f], 1)[0]
    assert abs(b[i] - direct) < 1e-10
    assert np.isnan(b[61]) and np.isfinite(b[62])
    c = D.rolling_beta(Dd, n=63, nmin=50, kind="corr")
    assert abs(c[i] - np.corrcoef(zb[w][f], za[w][f])[0, 1]) < 1e-10


def test_changes_pairs_13_weeks_and_known_date():
    reps = [date(2020, 1, 7) + timedelta(days=7 * k) for k in range(30)]
    t = pd.DataFrame({"report": reps, "release": [r + timedelta(days=3) for r in reps], "A": np.arange(30) * 0.01})
    ds = np.array([(date(2019, 12, 1) + timedelta(days=k)).isoformat() for k in range(400)])
    beta = np.arange(400, dtype=float)
    p = D.changes(t, ds, beta)
    assert len(p) == 30 - 13
    r0 = p.iloc[0]
    assert (r0.report - r0.prev).days == 91
    assert abs(r0.x - 0.13) < 1e-12
    assert r0.y == 91.0                     # beta is the day index: release-to-release 91 days
    assert all(p.known > p.report)


def test_steps_and_spans():
    reps = [date(2021, 1, 5) + timedelta(days=7 * k) for k in range(10)]
    t = pd.DataFrame({"report": reps, "A": [0.1, 0.1, 0.12, 0.45, 0.46, 0.44, 0.45, 0.2, 0.21, 0.2]})
    st = D.step_reports(t, thr=0.2)
    assert st == [reps[3], reps[7]]
    p = pd.DataFrame({"prev": [reps[0], reps[4], reps[5]], "report": [reps[3], reps[6], reps[8]]})
    assert D.spans_step(p, st).tolist() == [True, False, True]


def test_hac_cell_rule_and_verdicts():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(300)
    y = 0.5 * x + rng.standard_normal(300)
    seg = np.array(["P1"] * 75 + ["P2"] * 75 + ["P3"] * 75 + ["P4"] * 75)
    lines = {k: {"pass": 2.0, "contra": -2.0} for k in ["pooled", *C.PERIODS]}
    cl = S.is_cells(x, y, seg, lines, keep=np.ones(300, bool))
    assert cl["pooled"]["pass"] and cl["pooled"]["lag"] == 13
    assert S.is_verdict(cl) == "supports"
    cl["steps_out"]["b"] = -0.1            # the amendment: the steps-out slope must be > 0
    assert S.is_verdict(cl) == "inconclusive"
    cl2 = S.is_cells(x, -y, seg, lines)
    assert S.is_verdict(cl2) == "contradicts"
    h = S.hac_cell(x[:20], y[:20], {"pass": 1.0, "contra": -9.0})
    assert S.ho_verdict("inconclusive", h) == "inconclusive"
    assert S.ho_verdict("supports", h) == ("supports" if h["pass"] else "inconclusive")


def test_p_cal_and_std():
    assert abs(S.p_cal(2.0, 2.0) - C.norm_sf(1.645)) < 1e-12
    a = S.std(np.array([1.0, 2.0, 3.0]))
    assert abs(a.mean()) < 1e-12 and abs(a.std(ddof=1) - 1) < 1e-12
