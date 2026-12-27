"""CASCLONG offline tests: statistics, the matched null, event flags, the OI timing of DEF-P / DEF-N, the history-restart
rule, the trade simulator and the funding cost. Synthetic data only (no lake, no research files)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.casclong import common as C
from ai_trader.research.casclong import data as D
from ai_trader.research.casclong import money as MO

H = 3_600_000


def test_cluster_mean_singletons_match_classic_se():
    rng = np.random.default_rng(0)
    x = rng.normal(0.3, 1.0, 400)
    r = C.cluster_mean(x, np.arange(400))
    se = x.std(ddof=1) / math.sqrt(400)
    assert r["mean"] == pytest.approx(x.mean())
    assert r["se"] == pytest.approx(se, rel=1e-9)
    assert r["p_gt0"] < 0.01


def test_cluster_mean_widens_with_common_shocks():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(50), 10)
    x = rng.normal(0, 1, 50)[g] + rng.normal(0, 0.2, 500)
    a = C.cluster_mean(x, g)
    b = C.cluster_mean(x, np.arange(500))
    assert a["se"] > 2 * b["se"]
    assert a["clusters"] == 50


def test_cluster_ols_recovers_slope():
    rng = np.random.default_rng(2)
    x = rng.normal(size=600)
    y = 0.5 + 0.2 * x + rng.normal(size=600)
    r = C.cluster_ols(y, x, np.arange(600) // 3)
    assert r["coef"][1] == pytest.approx(0.2, abs=0.1)
    assert r["p_gt0"][1] < 0.01


def test_null_draws_expectation_and_missing_keys():
    ev_key = np.array(["a", "a", "b", "z"])
    pool_key = np.array(["a"] * 4 + ["b"] * 2)
    pool_val = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 20.0])
    nd = C.null_draws(ev_key, pool_key, pool_val, reps=4000, seed=3)
    assert list(nd["keep"]) == [True, True, True, False]
    assert nd["exp"][:3] == pytest.approx([2.5, 2.5, 15.0])
    assert nd["rep_means"].mean() == pytest.approx((2.5 + 2.5 + 15.0) / 3, rel=0.02)
    assert C.perm_p(100.0, nd["rep_means"]) == pytest.approx(1 / 4001)


def test_bh():
    rej = C.bh({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5, "e": float("nan")}, q=0.10)
    assert rej == {"a": True, "b": True, "c": True, "d": False, "e": False}
    assert not any(C.bh({"a": 0.053, "b": 0.06, "c": 0.9, "d": 0.9}, q=0.05).values())


def test_mde():
    assert C.mde(451) == pytest.approx(2.486 / math.sqrt(451), rel=1e-3)


def _hourly(n_days: int = 200, seed: int = 4) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * 24
    ts = np.arange(n, dtype=np.int64) * H + 1_600_000_000_000 // (4 * H) * (4 * H)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    oi = 1e6 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    return pl.DataFrame({"ts": ts, "open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "c15": c, "qv": np.full(n, 1e8),
                         "bq": np.full(n, 5e7), "n": np.full(n, 60), "oi": oi})


def test_panel_oi_timing_defp_and_defn():
    h = _hourly()
    p = D.panel(h)
    snap = dict(zip(h["ts"].to_list(), h["oi"].to_list()))
    i = 500
    t = int(p["close_ms"][i])
    assert p["oiP"][i] == pytest.approx(snap[t - 8 * H])
    assert p["oiN"][i] == pytest.approx(snap[t])
    assert p["doiP"][i] == pytest.approx(math.log(snap[t - 8 * H]) - math.log(snap[t - 12 * H]))
    assert p["doiN"][i] == pytest.approx(math.log(snap[t]) - math.log(snap[t - 4 * H]))
    assert p["c"][i] == pytest.approx(h.filter(pl.col("ts") == t - H)["close"][0])
    assert p["imb4"][i] == pytest.approx(0.0)


def test_flags_defp_and_defr_decluster():
    n = 200
    z = np.zeros(n)
    pc = np.full(n, 0.5)
    z[[10, 20, 30]] = [-2.5, 2.1, -3.0]
    pc[[10, 20]] = 0.05
    p = pl.DataFrame({"z_bar": z, "pct_doiP_90": pc})
    m, d = D.flags(p, "P")
    assert list(np.where(m)[0]) == [10, 20]
    assert d[10] == -1 and d[20] == 1
    r48 = np.zeros(n)
    r48[[50, 60, 100]] = -0.5
    q = pl.DataFrame({"z_bar": z, "r48": r48, "r48_q05": np.full(n, -0.1), "r48_q95": np.full(n, 0.1), "oi_off72": np.full(n, -0.06)})
    m, d = D.flags(q, "R")
    assert list(np.where(m)[0]) == [50, 100]          # 60 is within 42 closes of 50 (same direction)


def test_season_start_restarts_after_dead_run():
    n = 300
    t = np.arange(n, dtype=np.int64) * 4 * H
    qv = np.ones(n)
    qv[100:150] = 0.0                                   # 50 dead bars >= 42: restart at 150
    qv[200:210] = 0.0                                   # 10 dead bars: no restart
    p = pl.DataFrame({"close_ms": t, "c": np.ones(n), "qv4": qv})
    s = D.season_start(p)
    assert s[99] == t[0] and s[150] == t[150] and s[260] == t[150]


def test_trade_one_stop_gap_and_time_exit():
    t = 0
    hts = np.arange(-4, 30, dtype=np.int64) * H
    hop = np.full(len(hts), 100.0)
    hlo = np.full(len(hts), 99.0)
    hcl = np.full(len(hts), 101.0)
    px, tx = MO.trade_one(hts, hop, hlo, hcl, t, 100.0, 0.01, stop=False)
    assert px == 101.0 and tx == 24 * H
    k = np.searchsorted(hts, 5 * H)
    hop[k], hlo[k] = 90.0, 89.0                         # gap below the stop at hour 5
    px, tx = MO.trade_one(hts, hop, hlo, hcl, t, 100.0, 0.01, stop=True)
    assert px == pytest.approx(90.0) and tx == 6 * H
    hop[k], hlo[k] = 100.0, 95.0                        # intrabar touch: fill at the stop
    px, _ = MO.trade_one(hts, hop, hlo, hcl, t, 100.0, 0.01, stop=True)
    assert px == pytest.approx(100.0 * math.exp(-MO.STOP_K * 0.01))


def test_fund_cost_and_tier():
    ts = np.array([0, 8, 16], dtype=np.int64) * H
    rate = np.array([1e-4, 2e-4, 3e-4])
    assert MO.fund_cost(ts, rate, 8.0, 0, 16 * H) == pytest.approx(5e-4)
    assert MO.fund_cost(ts, rate, 8.0, 16 * H, 40 * H) == pytest.approx(3 * 3e-4)   # beyond the file: last rate x 3
    assert MO.tier(5e8, "bn") == 2e-4 and MO.tier(1e8, "bn") == 6e-4 and MO.tier(1e7, "bn") == 16e-4
    assert MO.tier(float("nan"), "by") == 16e-4
