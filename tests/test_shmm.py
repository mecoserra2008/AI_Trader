"""SHMM study helpers: variance ratio, FE / PPML estimators, objectives, gate detectors, resistance levels."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research import shmm_data as D
from ai_trader.research import shmm_gate as G
from ai_trader.research import shmm_pivot as PV
from ai_trader.research import shmm_s1 as S1
from ai_trader.research import shmm_stage1 as S
from ai_trader.research import shmm_stats as St


def test_vr_lomac_iid_and_mean_reverting():
    rng = np.random.default_rng(0)
    vr_iid = [D.vr_lomac(rng.standard_normal(672) * 0.01, 16) for _ in range(200)]
    v = np.array([x[0] for x in vr_iid])
    z = np.array([x[1] for x in vr_iid])
    assert abs(v.mean() - 1) < 0.05
    assert abs(z.mean()) < 0.2 and 0.7 < z.std() < 1.3
    e = rng.standard_normal(673)
    vr, zz = D.vr_lomac(np.diff(e) * 0.01, 16)           # MA(1) with theta = -1: strong reversion
    assert vr < 0.3 and zz < -3


def test_nw_and_holm():
    rng = np.random.default_rng(1)
    r = St.nw_mean(rng.standard_normal(500) + 0.3, 5)
    assert r["t"] > 3 and r["p_gt"] < 0.01
    adj = St.holm([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and abs(adj[2] - 0.06) < 1e-12 and abs(adj[1] - 0.06) < 1e-12


def test_fe_ols_recovers_slope_with_two_way_effects():
    rng = np.random.default_rng(2)
    n_i, n_t = 60, 40
    i = np.repeat(np.arange(n_i), n_t)
    t = np.tile(np.arange(n_t), n_i)
    x = rng.standard_normal(n_i * n_t) + 0.5 * i / n_i + 0.3 * np.sin(t)
    y = 2.0 * i / n_i + np.cos(t) - 0.7 * x + 0.3 * rng.standard_normal(len(x))
    r = St.fe_ols(y, x[:, None], i, t, ["x"])
    assert abs(r["x"]["b"] + 0.7) < 0.03 and r["x"]["p_lt"] < 1e-6


def test_ppml_fe_recovers_slope():
    rng = np.random.default_rng(3)
    n_i, n_t = 80, 50
    i = np.repeat(np.arange(n_i), n_t)
    t = np.tile(np.arange(n_t), n_i)
    a = rng.normal(0, 0.5, n_i)[i]
    w = rng.normal(0, 0.3, n_t)[t]
    x = rng.standard_normal(len(i))
    y = rng.poisson(np.exp(-1.0 + a + w - 0.4 * x))
    r = St.ppml_fe(y, x[:, None], i, t, ["x"])
    assert abs(r["x"]["b"] + 0.4) < 0.08 and r["x"]["p_lt"] < 1e-4


def test_cvar_maxdd_dsr():
    assert St.cvar(np.arange(100.0), 0.95) == np.mean(np.arange(95.0, 100.0))
    assert St.max_dd(np.array([1.0, -2.0, -1.0, 3.0, -0.5])) == 3.0
    rng = np.random.default_rng(4)
    d = St.deflated_sharpe(rng.standard_normal(500) * 0.01, rng.standard_normal(100) * 0.05)
    assert 0 <= d["dsr"] <= 1


def test_o3_feasibility():
    n = np.full(30, 100.0)
    net_ok = np.full(30, 1.0)                     # +0.01 per symbol-day, book +0.1 per day
    assert abs(S1.o3(net_ok, n) - 0.01) < 1e-12
    net_bad = net_ok.copy()
    net_bad[5] = -150.0                           # book -15 on one day: breaks the -10 daily stop
    assert S1.o3(net_bad, n) < -9


def test_cusum_hysteresis_cool():
    z = np.concatenate([np.zeros(20), np.full(10, 2.0), np.full(30, -1.0)])
    on = G._cusum(z)
    assert not on[:20].any() and on[25] and not on[-1]
    h = G._hyst(np.array([0.1, 0.8, 0.5, 0.35, 0.2, 0.9]), 0.7, 0.3)
    assert h.tolist() == [False, True, True, True, False, True]
    c = G._cool(np.array([False, True, True, False, False, False, False]), 2)
    assert c.tolist() == [False, True, True, True, True, False, False]


def test_round_levels_and_swing_resistance():
    assert PV.round_step(1.8085) == 0.1 and abs(PV.round_step(0.0039) - 0.0001) < 1e-15
    assert PV.near_round(1.8009, 0.001) and not PV.near_round(1.85, 0.001)
    # a swing high exactly at 2.00 touched twice later, never broken
    n = 60
    h = np.full(n, 1.95)
    c = np.full(n, 1.94)
    h[10] = 2.0
    h[30] = 1.999
    h[45] = 1.9995
    ts = D.DAY0_MS + np.arange(n, dtype=np.int64) * D.M15
    lev = PV.levels_at(int(ts[-1] + D.M15), ts, h, c, 0.01, 0.0)
    assert len(lev) == 1 and abs(lev[0] - 2.0) < 1e-12
    c2 = c.copy()
    c2[50] = 2.05                                  # closed above by > 0.25 sigma: no longer resistance
    assert PV.levels_at(int(ts[-1] + D.M15), ts, h, c2, 0.01, 0.0) == []


def test_design_ranks_bounded():
    g = pl.DataFrame({"age": [10.0, 100.0, 1000.0, 50.0], "ovh": [0.1, np.nan, 2.0, 0.5], "fund30": [1e-4, -1e-4, 0.0, 2e-4],
                      "tt": [0.1, -0.2, 0.0, 0.3], "r30": [0.1, -0.5, 0.2, 0.0], "innov": [0, 1, 0, 0]})
    X = S._design(g)
    assert X.shape == (4, 7)
    assert np.all(np.abs(X) <= 0.5 + 1e-12)
    assert math.isclose(X[1, 1], 0.0)             # missing overhang -> median rank 0
