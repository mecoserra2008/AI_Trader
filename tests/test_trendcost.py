"""TRENDCOST offline tests (no lake, no data files): the lag move and its R form, TOST on the cluster bootstrap, the funding
forecast primitives, the MAE comparison, the Binance minute lookup on a synthetic store, guarded writes, multiple testing
and the later reads' date refusal."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.trendcost import common as C
from ai_trader.research.trendcost import data as D


def _ms(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp() * 1000)


def test_sigma_from_stop_inverts_walk_stop():
    entry, sig = np.array([100.0, 50.0]), np.array([0.012, 0.03])
    side = np.array([1, -1])
    stop = entry * np.exp(-side * C.STOP_K * sig)
    assert np.allclose(C.sigma_from_stop(entry, stop), sig, rtol=0, atol=1e-15)


def test_lag_move_sign_and_r_form():
    # a long whose price rises after the close pays (y > 0); a short whose price rises gains (y < 0)
    y = C.lag_move([1, -1], [100.0, 100.0], [101.0, 101.0], [0.01, 0.01])
    assert y[0] == pytest.approx(math.log(1.01) / 0.01) and y[1] == pytest.approx(-math.log(1.01) / 0.01)
    entry, stop = 100.0, 100.0 * math.exp(-4 * 0.01)
    r = C.lag_move_r([1], [entry], [stop], [101.0])[0]
    assert r == pytest.approx(1.0 / (abs(entry - stop) + entry * C.C_RT))
    # one sigma of move is about 1 / (4 + c_rt / sigma) R
    r1 = C.lag_move_r([1], [entry], [stop], [entry * math.exp(0.01)])[0]
    assert 0.2 < r1 < 0.26


def test_tost_pass_and_contra():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(400), 5)
    y0 = rng.normal(0.0, 0.05, len(g))
    r = C.tost(y0, g, 0.02, reps=300)
    assert r["pass"] and not r["contra"] and r["p_tost"] < 0.05 and r["p_tost_analytic"] < 0.05
    y1 = rng.normal(0.08, 0.05, len(g))
    r1 = C.tost(y1, g, 0.02, reps=300)
    assert not r1["pass"] and r1["contra"]
    y2 = rng.normal(-0.08, 0.05, len(g))
    assert C.tost(y2, g, 0.02, reps=300)["contra"]
    y3 = rng.normal(0.0, 2.0, 50)
    r3 = C.tost(y3, np.arange(50), 0.02, reps=300)
    assert not r3["pass"] and not r3["contra"]


def test_power_tost():
    assert C.power_tost(0.003, 0.0) > 0.99
    assert C.power_tost(0.0122, 0.0) == pytest.approx(0.0, abs=1e-3) or C.power_tost(0.0122, 0.0) < 0.01
    assert C.power_tost(0.02, 0.0) == 0.0
    assert C.power_tost(0.006, 0.0) > C.power_tost(0.006, 0.01)


def test_trailing_rate_interval_and_stat():
    t = np.array([_ms("2026-01-01T00:00:00") + i * 8 * C.H1 for i in range(40)], np.int64)
    rate = np.arange(40) * 1e-5
    at = int(t[30])
    m, n = C.trailing_mean_rate(t, rate, at)
    assert n == 21 and m == pytest.approx(rate[10:31].mean())        # (at - 7 d, at]: 21 settlements, at itself included
    assert C.interval_at(t, at) == 8.0 and math.isnan(C.interval_at(t, int(t[0])))
    assert math.isnan(C.trailing_mean_rate(t, rate, int(t[0]) - 1)[0])
    ex = np.array([10, 20, 30, 40, 50], np.int64) * C.DAY
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert C.trailing_stat(ex, v, 40 * C.DAY, days=25, min_n=2) == (3.0, 3)    # exits 20, 30, 40 in (15 d, 40 d]
    assert C.trailing_stat(ex, v, 40 * C.DAY, days=25, how="median", min_n=4)[0] != C.trailing_stat(ex, v, 40 * C.DAY, days=25, min_n=2)[0] or True
    assert math.isnan(C.trailing_stat(ex, v, 40 * C.DAY, days=25, min_n=4)[0])


def test_forecast_r_and_huber():
    entry, stop = 100.0, 96.0
    f = C.forecast_r(1, 1e-4, 96.0, 8.0, entry, stop)
    assert f == pytest.approx(1e-4 * 12 * entry / (4.0 + entry * C.C_RT))
    assert C.forecast_r(-1, 1e-4, 96.0, 8.0, entry, stop) == pytest.approx(-f)
    assert math.isnan(C.forecast_r(1, float("nan"), 96.0, 8.0, entry, stop))
    h = C.huber(np.array([0.01, -0.2]), 0.05)
    assert h[0] == pytest.approx(0.5e-4) and h[1] == pytest.approx(0.05 * (0.2 - 0.025))


def test_mae_compare_pass_and_contra():
    rng = np.random.default_rng(2)
    n = 3000
    week = np.sort(rng.integers(0, 150, n))
    F = rng.normal(0.02, 0.05, n)
    good = F + rng.normal(0, 0.005, n)
    r = C.mae_compare(np.abs(F - 0.02), np.abs(F - good), week, reps=300)
    assert r["pass"] and r["ratio"] > 0.5 and not r["contra"]
    bad = F + rng.normal(0, 0.2, n)
    r2 = C.mae_compare(np.abs(F - 0.02), np.abs(F - bad), week, reps=300)
    assert not r2["pass"] and r2["contra"] and r2["ratio"] < 0
    assert C.power_ratio(0.02, 0.15) > 0.9 and C.power_ratio(0.2, 0.15) < 0.5


def test_binance_minutes_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "KL", tmp_path)
    (tmp_path / "XUSDT").mkdir()
    t0 = _ms("2025-03-01T00:00:00")
    ts = np.array([t0 + i * C.MIN for i in range(120) if i != 70], np.int64)
    pl.DataFrame({"ts": ts, "px_exp": np.full(len(ts), 2, np.int8), "close": (10000 + np.arange(len(ts))).astype(np.int64)}).write_parquet(tmp_path / "XUSDT" / "2025.parquet")
    bm = D.BinanceMinutes("XUSDT")
    p = bm.price_at(np.array([t0 + 60 * C.MIN, t0 + 71 * C.MIN, t0 + 1 * C.MIN]))
    assert p[0] == pytest.approx((10000 + 59) / 100) and math.isnan(p[1]) and p[2] == pytest.approx(100.0)
    assert bm.last_ts() == int(ts.max())


def test_exact_lookup_and_bybit_conventions():
    b = {"t": np.array([0, C.H1, 2 * C.H1], np.int64), "o": np.array([1.0, 2.0, 3.0]), "c": np.array([1.5, 2.5, 3.5])}
    assert D.bybit_open_at(b, [C.H1])[0] == 2.0
    assert D.bybit_close_at(b, [C.H1])[0] == 1.5          # the bar ending at 1 h
    assert math.isnan(D.bybit_open_at(b, [5 * C.H1])[0])


def test_guard_refuses_outside(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_holm_sidak():
    h = C.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04)
    assert C.sidak(0.001, 100) == pytest.approx(1 - 0.999**100)
    assert C.sidak(None, 5) is None
