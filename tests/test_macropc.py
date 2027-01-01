"""Offline tests for MACROPC (pure functions; no data files read)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research.macropc import common as C
from ai_trader.research.macropc import data as D
from ai_trader.research.macropc import models as M


def test_era_of_and_months():
    assert C.era_of("2017-01-01") == "E1"
    assert C.era_of("2020-12-01") == "E1"
    assert C.era_of("2021-01-01") == "E2"
    assert C.era_of("2026-06-01") == "E2"
    assert C.era_of("2026-07-01") == "HO"
    assert C.era_of("2026-12-01") is None
    assert C.era_of("2016-12-01") is None
    ms = D.months("2020-11-15", "2021-03-01")
    assert ms == [date(2020, 11, 1), date(2020, 12, 1), date(2021, 1, 1), date(2021, 2, 1)]
    assert D.month_add(date(2020, 12, 1), 1) == date(2021, 1, 1) and D.month_add(date(2021, 1, 1), -13) == date(2019, 12, 1)


def test_snap_file_point_in_time():
    df = pd.DataFrame({"obs_date": [date(2020, 1, 1), date(2020, 2, 1), date(2020, 2, 1)], "value": [1.0, 2.0, 2.5],
                       "eff": pd.to_datetime(["2020-02-17", "2020-03-17", "2020-05-01"], utc=True)})
    o, v = D.snap_file(df, D.utc(date(2020, 3, 1)))
    assert list(v) == [1.0]
    o, v = D.snap_file(df, D.utc(date(2020, 4, 1)))
    assert list(v) == [1.0, 2.0]
    o, v = D.snap_file(df, D.utc(date(2020, 6, 1)))
    assert list(v) == [1.0, 2.5]


def test_transforms():
    raw = {"X": {"L": np.array([1.0, 2.0, 4.0]), "Y": np.array([np.nan, 3.0, 5.0])}}
    assert np.allclose(D.transform(raw, "X", "d")[1:], [1.0, 2.0])
    assert np.allclose(D.transform(raw, "X", "dlog")[1:], [np.log(2), np.log(2)])
    assert np.allclose(D.transform(raw, "X", "dyoy")[2:], [2.0])
    assert np.isnan(D.transform(raw, "X", "d")[0])


def test_cluster_compression():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(300)
    b = rng.standard_normal(300)
    Z = np.column_stack([a, a + 0.05 * rng.standard_normal(300), b, b + 0.05 * rng.standard_normal(300), rng.standard_normal(300)])
    reps, lab, _ = M.cluster(Z)
    assert len(reps) == 3 and len(set(lab)) == 3
    assert lab[0] == lab[1] and lab[2] == lab[3] and lab[4] not in (lab[0], lab[2])
    v_all, v_rep = M.vif(Z), M.vif(Z[:, reps])
    assert v_all.max() > 50 and v_rep.max() < 2


def test_macrofit_drops_constant_and_scores():
    rng = np.random.default_rng(1)
    Z = np.column_stack([rng.standard_normal((100, 4)), np.zeros(100)])
    mf = M.MacroFit(Z)
    assert 4 not in mf.keep and mf.k == 3
    F = mf.pc3(Z)
    assert F.shape == (100, 3)
    assert abs(F[:, 0].mean()) < 1e-8


def test_qlike_and_nw_t():
    rv = np.array([1.0, 2.0])
    q = M.qlike(rv, np.log(rv), np.zeros(2))
    assert np.allclose(q, 0.0)
    assert np.all(M.qlike(rv, np.log(rv) + 0.3, np.zeros(2)) > 0)
    rng = np.random.default_rng(2)
    d = rng.standard_normal(400) + 0.5
    mu, t = M.nw_t(d, 3)
    assert abs(mu - 0.5) < 0.2 and t > 5
    assert np.isnan(M.nw_t(np.array([1.0, 2.0]), 3)[1])


def test_null_panels_keep_marginals():
    rng = np.random.default_rng(3)
    Z = np.vstack([np.full(3, np.nan), rng.standard_normal((120, 3)).cumsum(0)])
    S = M.shift_panel(Z, 30)
    assert np.isnan(S[0]).all() and np.allclose(np.sort(S[1:], 0), np.sort(Z[1:], 0))
    A = M.aaft_panel(Z, rng)
    assert np.isnan(A[0]).all() and np.allclose(np.sort(A[1:], 0), np.sort(Z[1:], 0))
    assert not np.allclose(A[1:], Z[1:])


def test_walk_forward_recovers_planted_factor():
    rng = np.random.default_rng(4)
    n = 140
    months = D.months("2015-01-01", "2026-09-01")[:n]
    f = rng.standard_normal(n)
    xm = rng.standard_normal(n)
    y = 0.5 * xm + 1.0 * f + 0.3 * rng.standard_normal(n)
    rows = pd.DataFrame({"month": months, "y": y, "xw": rng.standard_normal(n), "xm": xm, "xq": rng.standard_normal(n),
                         "era": [C.era_of(str(m)) for m in months]})
    Z = np.column_stack([f, f + 0.01 * rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)])
    rk = np.arange(n)
    oos = M.oos_index(rows)
    des = M.designs(Z, rk, oos, ("pc3",))
    base = M.forecasts(rows, oos, "har")
    fc = M.forecasts(rows, oos, "ols", des)
    c = M.dm_cells(rows, oos, base, fc, loss="mse")
    assert c["pooled"]["d"] > 0 and c["pooled"]["t"] > 3


def test_verdict_rules():
    L = {"pass": 2.0, "contra": -2.5, "era_contra": {"E1": -2.2, "E2": -2.2}, "ho_pass": 3.0, "ho_contra": -3.0}
    good = {"pooled": {"n": 114, "d": 0.1, "t": 2.3}, "E1": {"n": 48, "t": 1.0}, "E2": {"n": 66, "t": 2.0}, "HO": {"n": 5, "d": 0.2, "t": 3.5}}
    assert M.is_verdict(good, L) == "supports" and M.ho_verdict(good, L, "supports") == "supports"
    era_bad = {**good, "E1": {"n": 48, "t": -2.4}}
    assert M.is_verdict(era_bad, L) == "inconclusive"
    bad = {**good, "pooled": {"n": 114, "d": -0.1, "t": -2.6}}
    assert M.is_verdict(bad, L) == "contradicts"
    assert M.ho_verdict(good, L, "inconclusive") == "inconclusive"
    assert M.ho_verdict({**good, "HO": {"n": 4, "d": 0.2, "t": 9.0}}, L, "supports") == "inconclusive"


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    assert C.p_cal(1.645, 1.645) == C.norm_sf(1.645)
