"""PAIRMETRICS: metric formulas on known series, CPCV path assembly, and the re-costing engine against spreads2.run_rule."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.pairmetrics import engine as G
from ai_trader.research.pairmetrics import metrics as M
from ai_trader.research.pairmetrics.study import cpcv_paths
from ai_trader.research.spreads2 import core as C


def test_cagr_known():
    r = [0.1, -0.5, 0.2]  # equity 1 -> 1.1 -> 0.55 -> 0.66
    assert M.cagr(r) == pytest.approx(0.66 ** (365 / 3) - 1)
    assert M.cagr([0.001] * 365) == pytest.approx(1.001**365 - 1)
    assert M.equity(r, 1000)[-1] == pytest.approx(660.0)


def test_maxdd_known():
    d = M.drawdown([0.1, -0.5, 0.2], e0=1000)
    assert d["maxdd"] == pytest.approx(0.5)  # 1100 -> 550
    assert d["maxdd_usd"] == pytest.approx(550.0)
    assert d["ttr_days"] is None and d["dd_days_max"] == 2
    d2 = M.drawdown([0.1, -0.1, 0.2, 0.0])  # 1.1 -> 0.99 -> 1.188: recovered one day after the trough
    assert d2["maxdd"] == pytest.approx(0.1) and d2["ttr_days"] == 1 and d2["dd_days_max"] == 1
    assert M.drawdown([0.01, 0.02])["maxdd"] == 0.0


def test_calmar_known():
    r = [0.1, -0.5, 0.2]
    assert M.calmar(r) == pytest.approx((0.66 ** (365 / 3) - 1) / 0.5)
    r2 = [0.1, -0.1, 0.2, 0.0]
    assert M.calmar(r2) == pytest.approx(M.cagr(r2) / 0.1)


def test_sortino_known():
    r = np.array([0.02, -0.01, 0.03, -0.02])
    dd = math.sqrt((0.01**2 + 0.02**2) / 4)
    assert M.sortino(r) == pytest.approx(0.005 / dd * math.sqrt(365))


def test_sharpe_var_worst():
    r = np.array([0.01, -0.01, 0.02, 0.0, -0.02])
    assert M.sharpe(r) == pytest.approx(np.mean(r) / np.std(r, ddof=1) * math.sqrt(365))
    assert M.sharpe(r, 0.037) < M.sharpe(r)
    v, cv = M.var_cvar(np.arange(-50, 50) / 1000, 0.95)
    assert v == pytest.approx(-np.quantile(np.arange(-50, 50) / 1000, 0.05)) and cv >= v
    assert M.worst_period([0.1, -0.1, -0.1, 0.05], np.array([1, 1, 2, 2])) == pytest.approx(0.9 * 1.05 - 1)


def test_tearsheet_decomposition_and_trades():
    r = np.array([0.01, -0.005, 0.0, 0.002])
    tr = {"net_usd": [5.0, -2.0, 1.0], "net_bp": [10, -4, 2], "hold_h": [1, 2, 3], "exposure": 0.1, "turnover": 50.0,
          "comps_usd": {"capture": 10.0, "fee": -6.0}}
    t = M.tearsheet(r, 1000, trades=tr)
    assert t["profit_factor"] == pytest.approx(6 / 2) and t["hit_trades"] == pytest.approx(2 / 3)
    assert t["final_equity"] == pytest.approx(1000 * np.prod(1 + r))
    assert t["pnl_capture_usd"] == 10.0 and t["hit_days_active"] == pytest.approx(2 / 3)


def test_cpcv_paths_cover_each_block_once():
    paths = cpcv_paths(6)
    assert len(paths) == 5
    splits = C.cpcv_splits(6)
    used = set()
    for p in paths:
        assert [b for b, _ in p] == list(range(6))
        for b, s in p:
            assert b in splits[s]
            used.add((b, s))
    assert len(used) == 30  # every (block, split) pair used exactly once


def _toy_ctx(seed=0, n=288 * 6):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-08-01", periods=n, freq="5min", tz="UTC")
    common = np.cumsum(rng.normal(0, 1e-3, n))
    dev = np.zeros(n)
    for t in range(1, n):
        dev[t] = 0.9 * dev[t - 1] + rng.normal(0, 4e-4)
    pa, pb = 100 * np.exp(common + dev), 100 * np.exp(common)
    ra = np.r_[0.0, pa[1:] / pa[:-1] - 1]
    rb = np.r_[0.0, pb[1:] / pb[:-1] - 1]
    fa, fb = np.zeros(n), np.zeros(n)
    fa[::96] = 1e-4
    ps = C.PS("TOY", "A", "B", "SAME")
    day = ((idx - idx[0].normalize()) // pd.Timedelta(days=1)).to_numpy().astype(int)
    p = C.Panel(ps, idx, np.log(pa / pb), ra, rb, fa, fb, np.ones(n, bool), np.full(n, -1.0), np.zeros((n, 4)),
                np.array([], int), day, "b")
    leg = {"maker_fee": 2.0, "taker_fee": 5.5, "half_spread": 2.0}
    p.costs = {"a": dict(leg), "b": dict(leg, half_spread=0.5),
               "levels": {"TT": (7.5, 6.5), "MT": (7.5, 4.0), "MM": (4.0, 4.0)}}
    ctx = G.Ctx("TOY", p, None, None, {}, C.robust_sigma(p.d), (12, 48, 288), 290, np.ones(n, bool), [], 1, {}, ("S",))
    return ctx


def test_engine_reproduces_run_rule():
    ctx = _toy_ctx()
    p = ctx.p
    test = np.zeros(len(p.d), bool)
    test[288 * 2:288 * 5] = True
    e = p.d - p.d.mean()
    for lv in G.LEVELS:
        lo, hi = 288 * 2, 288 * 5
        tr = C.find_trades(e, ctx.sig, p.live, 2.0, 48, lo, hi)
        assert len(tr) > 3
        arr = np.array([(a, x, s, -1.0, hi) for a, x, s in tr], float)
        ev = G.evaluate(ctx, arr, test, lv, "i")
        ca, cb = p.costs["levels"][lv]
        ref = C.net(C.run_rule(p, e, ctx.sig, 2.0, 48, lo, hi), ca, cb)[np.unique(p.day[test])]
        assert np.allclose(ev["net"][0], ref, atol=1e-9)
        assert np.nansum(ev["tnet"]) == pytest.approx(ref.sum())


def test_fill_scenarios_limits():
    ctx = _toy_ctx(1)
    p = ctx.p
    test = np.zeros(len(p.d), bool)
    test[288:288 * 6] = True
    e = p.d - p.d.mean()
    tr = C.find_trades(e, ctx.sig, p.live, 2.0, 48, 288, 288 * 6)
    arr = np.array([(a, x, s, -1.0, 288 * 6) for a, x, s in tr], float)
    i = G.evaluate(ctx, arr, test, "MT", "i")["net"].sum()
    one = G.evaluate(ctx, arr, test, "MT", "ii_taker", f=1.0, expect=True)
    # f = 1: identical trades, only the maker markout changes (2 -> 4 bp on the thin leg per fill)
    assert one["net"].sum() == pytest.approx(i - 2.0 * 2 * len(arr))
    assert G.evaluate(ctx, arr, test, "MT", "ii_miss", f=0.0, expect=True)["net"].sum() == pytest.approx(0.0)
    tt = G.evaluate(ctx, arr, test, "TT", "ii_taker", f=0.0, expect=True)["net"].sum()
    assert tt == pytest.approx(G.evaluate(ctx, arr, test, "TT", "i")["net"].sum())  # nothing rests at TT
    sims = G.evaluate(ctx, arr, test, "MT", "ii_taker", f=0.3, nsim=400, seed=3)["net"].sum(1).mean()
    ex = G.evaluate(ctx, arr, test, "MT", "ii_taker", f=0.3, expect=True)["net"].sum()
    assert sims == pytest.approx(ex, rel=0.15, abs=5.0)
