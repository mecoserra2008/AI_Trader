"""PAYSCAN offline tests: statistics, point-in-time regimes, the D-PAY-R screen and the maker formula on a synthetic lake day."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.payscan import common as C


def test_ar1_half_life_recovers_phi():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal()
    a = C.ar1(x + 5.0)                      # intercept does not matter
    assert abs(a["phi"] - 0.8) < 0.02
    assert abs(a["half_life"] - math.log(0.5) / math.log(0.8)) < 0.3
    assert C.half_life(1.0) == float("inf") and C.half_life(-0.2) == 0.0


def test_nw_se_lag0_is_iid_and_grows_with_autocorrelation():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5000)
    assert abs(C.nw_se(x, 0) - x.std() / math.sqrt(len(x))) < 1e-12
    y = np.convolve(x, np.ones(10) / 10, mode="valid")
    assert C.nw_se(y, 30) > 2 * C.nw_se(y, 0)
    assert C.lag_for(float("inf"), 7) == C.LAG_CAP and C.lag_for(1.0, 7) == 7 and C.lag_for(10.0, 7) == 30


def test_cluster_se_matches_iid_for_singletons():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(400)
    g = np.arange(400)
    iid = x.std(ddof=0) / math.sqrt(400)
    assert abs(C.cluster_se(x, g) - iid * math.sqrt(400 / 399)) < 1e-12


def test_trailing_tercile_is_point_in_time():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(600)
    a = C.trailing_tercile(x)
    y = x.copy()
    y[500:] += 100.0                        # a planted future shock
    b = C.trailing_tercile(y)
    assert (a[:500] == b[:500]).all()
    assert (a[:180] == -1).all() and (a[180:] >= 0).all()


def test_regime_at_uses_latest_0100_and_latest_4h_close():
    d0 = 20000
    reg = {"days": np.arange(d0, d0 + 5), "vol": np.array([0, 1, 2, 0, 1], np.int8), "fund": np.array([2, 2, 1, 1, 0], np.int8),
           "cts": np.array([(d0 + 1) * C.DAY, (d0 + 1) * C.DAY + 4 * C.H], np.int64), "cell": np.array([3, 7], np.int8)}
    t = np.array([(d0 + 1) * C.DAY + 30 * 60_000, (d0 + 1) * C.DAY + C.H, (d0 + 1) * C.DAY + 4 * C.H - 1, (d0 + 1) * C.DAY + 4 * C.H], np.int64)
    vol, fund, v0 = C.regime_at(reg, t)
    assert vol.tolist() == [0, 1, 1, 1]      # 00:30 still sees day d0's 01:00 state
    assert v0.tolist() == [3, 3, 3, 7]


def _row(klass, margin_is, margin_ho, years=6, n_per=30, cash=0.0, rate=None, rt=0.0, kind="trade"):
    days = []
    m = []
    for y in range(years):
        base = C.day_of(__import__("datetime").date(2020 + y, 1, 10))
        days += [base + i for i in range(n_per)]
        m += [margin_is] * n_per
    days += [C.CUT_D + i for i in range(20)]
    m += [margin_ho] * 20
    m = np.array(m) + np.random.default_rng(4).normal(0, 1e-4, len(m))
    n = len(m)
    o = pl.DataFrame({"day": np.array(days), "vol": np.zeros(n, np.int8), "fund": np.zeros(n, np.int8), "v0": np.zeros(n, np.int8),
                      "gross": m + 0.001, "cost": np.full(n, 0.001), "margin": m, "cash": np.full(n, cash)})
    return C.Row("T", "test", klass, "u", kind, 52, 52, 1.0, 4, o, rate if rate is not None else m, "day", rt_cost=rt)


def test_screen_clears_fails_and_watch():
    s = C.summarize(_row("E", 0.002, 0.001))
    assert s["screen"]["status"] == "CLEARS"
    s = C.summarize(_row("E", 0.002, -0.001))
    assert s["screen"]["status"] == "FAILS" and s["screen"]["failed"] == ["S2"]
    r = _row("E", 0.002, 0.001)
    r.obs = r.obs.filter(pl.col("day") < C.CUT_D + 5)          # 5 HO trades < 10 -> HO-THIN -> WATCH
    assert C.summarize(r)["screen"]["status"] == "WATCH"
    # C-cash: a positive margin that does not beat cash fails S1
    assert C.summarize(_row("C-cash", 0.002, 0.002, cash=0.003, kind="day"))["screen"]["S1"] is False


def test_screen_c_persistence_rule():
    rng = np.random.default_rng(5)
    noise = rng.standard_normal(500)                          # half-life ~0 -> fails a 10-day break-even
    r = _row("C", 0.002, 0.002, rate=noise, rt=0.0215, kind="trade")   # gross 0.003/day -> break-even ~7 days
    s = C.summarize(r)
    assert s["screen"]["S3"] is False and s["screen"]["status"] == "FAILS"
    x = np.zeros(3000)
    for t in range(1, len(x)):
        x[t] = 0.98 * x[t - 1] + rng.standard_normal()
    r = _row("C", 0.002, 0.002, rate=x, rt=0.0215, kind="trade")
    assert C.summarize(r)["screen"]["S3"] is True


def test_maker_formula_on_synthetic_lake_day(tmp_path):
    pytest.importorskip("duckdb")
    from ai_trader.research.payscan import maker as M

    n = 60
    ts = 1_790_000_000_000 + np.arange(n) * 3000
    mid = 100.0 * np.ones(n)
    mid[11:] = 100.01                                          # +1 bp after the taker buy in candle 10
    buy = np.zeros(n)
    buy[10] = 1000.0
    d = pl.DataFrame({"symbol": ["BTCUSDT"] * n, "event_ts": ts, "buy_notional": buy, "sell_notional": np.zeros(n),
                      "mid": mid, "spread_bps": np.full(n, 0.5)})
    dd = tmp_path / "date=2026-11-10"
    dd.mkdir()
    d.write_parquet(dd / "part.parquet")
    s = M.day_stats(str(dd), ["BTCUSDT"]).row(0, named=True)
    cap = s["half"] / s["V_ok"] * 1e4
    adv = s["as_1m"] / s["V_1m"] * 1e4
    assert abs(cap - 0.25) < 1e-9                              # half of a 0.5 bp spread
    assert abs(adv - 1.0) < 1e-6                               # the 1 bp move against the maker
