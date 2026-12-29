"""Offline tests for block SCALE (src/ai_trader/research/scale/). No lake access."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from ai_trader.research.scale import common as C
from ai_trader.research.scale import f3 as F
from ai_trader.research.scale import panel as P
from ai_trader.research.scale import scale1 as S1
from ai_trader.research.scale import scale2 as S2


def test_guard_refuses_lake_and_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
    assert C.guard(C.OUT / "tmp_test.json").name == "tmp_test.json"


def test_transfer_exact_linear_and_rule():
    rng = np.random.default_rng(0)
    def mk(n):
        lnT = rng.uniform(12, 21, n)
        lnRV = rng.uniform(-4.5, -2, n)
        return pd.DataFrame({"lnT": lnT, "lnRV": lnRV, "y": -5 + 0.9 * lnT - 1.5 * lnRV})
    A, B = mk(60), mk(150)
    t = S1.transfer(A, B)
    assert abs(t["r2_B"] - 1) < 1e-10 and abs(t["slope"] - 1) < 1e-10
    assert np.allclose(t["coef"], [-5, 0.9, -1.5])
    assert S1.verdict(t, {"r2_B_ci90": [0.75, 0.9], "slope_ci90": [0.9, 1.1]}) == "supports"
    assert S1.verdict({**t, "r2_B": 0.78}, {"r2_B_ci90": [0.65, 0.86], "slope_ci90": [0.94, 1.14]}) == "inconclusive"
    assert S1.verdict({**t, "r2_B": 0.5}, {"r2_B_ci90": [0.4, 0.6], "slope_ci90": [0.9, 1.1]}) == "contradicts"
    assert S1.gate_open({"r2_B": 0.71, "slope": 1.2}) and not S1.gate_open({"r2_B": 0.69, "slope": 1.0})


def test_oos_r2_penalises_bias():
    y = np.arange(10.0)
    assert C.oos_r2(y, y) == 1.0
    assert C.oos_r2(y, y + 1) < 1.0
    s, _ = C.calib_slope(y, y + 1)
    assert abs(s - 1) < 1e-12


def test_holm_and_sidak():
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04) and h["c"] is None
    assert C.sidak(0.01, 1) == pytest.approx(0.01)
    assert C.sidak(0.5, 100) == pytest.approx(1.0)


def test_bin_edges():
    b = F.bin_of(np.array([1e-8, 1e-7, 1.0001e-7 * 10 ** 0.25, 1.0, 100.0]))
    assert list(b) == [0, 0, 1, 28, 31]


def test_sigma_1m_uses_only_past_minutes():
    mid = np.full(F.NSLOT, 100.0)
    rng = np.random.default_rng(1)
    lr = rng.normal(0, 1e-3, F.NSLOT // 20)
    me = 100 * np.exp(np.cumsum(lr))
    mid[19::20] = me
    ok = np.ones(F.NSLOT, bool)
    s = F.sigma_1m(mid, ok)
    j = 200                                    # minute 200: returns of minutes 140..199 (minute-end mids 139..199)
    r = np.diff(np.log(me))[139:199]
    assert s[20 * j] == pytest.approx(math.sqrt(np.mean(r ** 2)))
    # changing a future mid does not change sigma at minute j
    mid2 = mid.copy()
    mid2[20 * j + 19] *= 1.5
    assert F.sigma_1m(mid2, ok)[20 * j] == s[20 * j]
    assert np.isnan(s[20 * 30])                 # < 45 minutes of history


def test_symbol_bins_known_move():
    g = {c: np.full(F.NSLOT, np.nan) for c in F.COLS[2:-1]}
    rng = np.random.default_rng(2)
    lr = rng.normal(0, 1e-4, F.NSLOT)
    mid = 100 * np.exp(np.cumsum(lr))
    g.update(mid=mid, book_cov=np.ones(F.NSLOT), book_span_bps=np.full(F.NSLOT, 150.0), ofi=rng.normal(0, 1, F.NSLOT),
             buy_notional=np.full(F.NSLOT, 2000.0), sell_notional=np.full(F.NSLOT, 1000.0),
             depth_bid_100=np.full(F.NSLOT, 5e5), depth_ask_100=np.full(F.NSLOT, 5e5),
             depth_bid_25=np.full(F.NSLOT, 1e5), depth_ask_25=np.full(F.NSLOT, 1e5))
    rows = F.symbol_bins(g)
    r = [x for x in rows if x[0] == "100" and x[1] == 0 and x[2] == "all"]
    assert len(r) == 1
    band, k, sub, b, n, sy, syy, sx, ssx, sbp = r[0]
    assert b == int(F.bin_of(np.array([1e-3]))[0]) and sx / n == pytest.approx(1e-3)
    # y = sign(q) (ln m_t - ln m_{t-1}) / sigma: sum of bp moves equals 1e4 * sum of the used returns
    assert sbp / n == pytest.approx(1e4 * lr[1:].mean(), rel=0.2, abs=0.5)


def test_minute_frame_returns_only_consecutive():
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    ts = [t0 + timedelta(minutes=m) for m in (0, 1, 3, 59)]
    df = pl.DataFrame({"symbol": ["X"] * 4, "event_ts": ts, "buy_notional": [1.0] * 4, "sell_notional": [1.0] * 4,
                       "mid": [100.0, 101.0, 102.0, 103.0], "spread_bps": [1.0] * 4, "book_cov": [1.0] * 4,
                       "book_span_bps": [200.0] * 4, "depth_bid_25": [1.0] * 4, "depth_ask_25": [1.0] * 4,
                       "depth_bid_100": [2.0] * 4, "depth_ask_100": [3.0] * 4})
    f = P.minute_frame(df)
    r = f["r1"].to_list()
    assert r[0] is None and r[1] == pytest.approx(math.log(1.01)) and r[2] is None and r[3] is None
    assert f["ld100"].to_list()[0] == pytest.approx(math.log(5.0))
    hv = P.day_hour_rv(f)
    assert hv.height == 0                      # one hour-end mid only: no hourly return


def test_impact_scaling():
    L = pd.DataFrame({"qf": [1.0, 1.0], "sigma_d": [0.04, 0.04], "lnT30": [math.log(1e8)] * 2})
    D = np.array([1e7, 1e7])
    par = {"Y": 4.0, "lam": 2.0, "delta": 0.3, "Ylit": 1.0}
    i1 = S2.impact("M1", 1e6, L, D, par)
    i4 = S2.impact("M1", 4e6, L, D, par)
    assert np.allclose(i4, 2 * i1)
    assert np.allclose(i1, 4.0 * 0.04 / math.sqrt(1440) * math.sqrt(0.1))
    assert np.allclose(S2.impact("M3", 1e6, L, D, par), 0.001)
    assert np.allclose(S2.impact("M4", 1e6, L, D, par), 0.04 * math.sqrt(0.01))
    assert np.allclose(S2.impact("M2", 2e6, L, D, par) / S2.impact("M2", 1e6, L, D, par), 2 ** 0.3)


def test_cost_streams_book_on_leg_day():
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    L = pd.DataFrame({"symbol": ["BTCUSDT", "BTCUSDT"], "day": [idx[1], idx[3]], "rel": [20.0, 10.0]})
    cs = S2.cost_streams(L, np.array([0.001, 0.002]), idx)
    assert cs["BTCUSDT"].tolist() == pytest.approx([0, 0.02, 0, 0.02, 0])
    assert cs["SUIUSDT"].sum() == 0


def test_stationary_indices():
    rng = np.random.default_rng(3)
    ix = C.stationary_indices(500, 20.0, rng)
    assert len(ix) == 500 and ix.min() >= 0 and ix.max() < 500
    runs = np.mean(np.diff(ix) == 1)
    assert runs > 0.8
