"""Tests for the WKMM weekend TradFi-perp market-making study (calendar, statistics, replay mechanics)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ai_trader.research import wkmm_data as wd
from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws


def test_spy_refused_everywhere():
    assert wd.refuse_spy(["SPYUSDT", "QQQUSDT", "spyxUSDT"]) == ["QQQUSDT"]
    with pytest.raises(AssertionError):
        ws.load_k1m("SPYUSDT")
    with pytest.raises(AssertionError):
        wd.klines_1m("SPYUSDT", pd.Timestamp("2026-12-11", tz="UTC"), pd.Timestamp("2026-12-12", tz="UTC"))


def test_weekend_clock_est_and_edt():
    # EST weekend (Dec): NYSE close 21:00 UTC, W_q 01:00 Sat .. 22:00 Sun UTC, CME reopen 23:00 UTC
    t = ws.weekend_times(date(2026, 12, 4), "us_stock")
    assert t["t_c"] == pd.Timestamp("2026-12-04 21:00", tz="UTC")
    assert t["ws"] == pd.Timestamp("2026-12-05 01:00", tz="UTC")
    assert t["te"] == pd.Timestamp("2026-12-06 22:00", tz="UTC")
    assert t["t1"] == pd.Timestamp("2026-12-06 00:00", tz="UTC")
    assert t["t_open"] == pd.Timestamp("2026-12-07 14:35", tz="UTC")
    # EDT weekend (Sep): close 20:00 UTC; Labor Day Monday -> reopen Tuesday
    t = ws.weekend_times(date(2026, 9, 4), "etf")
    assert t["t_c"] == pd.Timestamp("2026-09-04 20:00", tz="UTC")
    assert t["t_open"] == pd.Timestamp("2026-09-08 13:35", tz="UTC")
    # commodities: 17:00 ET close, CME reopen + 30 min
    t = ws.weekend_times(date(2026, 12, 4), "metal")
    assert t["t_c"] == pd.Timestamp("2026-12-04 22:00", tz="UTC")
    assert t["t_open"] == pd.Timestamp("2026-12-06 23:30", tz="UTC")


def test_holiday_and_early_close():
    # Good Friday 2026-04-03: last trading day Thursday
    t = ws.weekend_times(date(2026, 4, 3), "us_stock")
    assert t["t_c"] == pd.Timestamp("2026-04-02 20:00", tz="UTC")
    # day after Thanksgiving: 13:00 ET early close = 18:00 UTC
    t = ws.weekend_times(date(2026, 11, 27), "us_stock")
    assert t["t_c"] == pd.Timestamp("2026-11-27 18:00", tz="UTC")
    # Asian equities
    t = ws.weekend_times(date(2026, 12, 4), "asia_equity", "KR")
    assert t["t_c"] == pd.Timestamp("2026-12-04 06:30", tz="UTC")
    assert t["t_open"] == pd.Timestamp("2026-12-07 00:05", tz="UTC")


def test_download_window_covers_close_and_open():
    s, e = wd.download_window(date(2026, 4, 3))
    assert s == pd.Timestamp("2026-04-02 12:00", tz="UTC")
    s, e = wd.download_window(date(2026, 9, 4))
    assert e == pd.Timestamp("2026-09-08 16:00", tz="UTC")
    s, _ = wd.download_window(date(2026, 12, 4), start_hour=0)
    assert s == pd.Timestamp("2026-12-04 00:00", tz="UTC")


def test_price_at_uses_bar_ending_at_ts_and_staleness():
    t = pd.date_range("2026-12-04 20:50", periods=10, freq="1min", tz="UTC")
    bars = pd.DataFrame({"t": t, "c": np.arange(10.0) + 100})
    # bar ending 20:55 is the bar opening 20:54 -> index 4
    assert ws.price_at(bars, pd.Timestamp("2026-12-04 20:55", tz="UTC")) == 104.0
    assert np.isnan(ws.price_at(bars, pd.Timestamp("2026-12-05 03:00", tz="UTC"), max_stale_min=60))


def test_variance_ratio_random_walk_and_reverting():
    rng = np.random.default_rng(0)
    vr, z = ws.variance_ratio(rng.standard_normal(5000))
    assert abs(vr - 1) < 0.15 and abs(z) < 3
    e = rng.standard_normal(5001)
    vr2, z2 = ws.variance_ratio(np.diff(e))   # MA(1) with theta -1: strongly mean reverting
    assert vr2 < 0.3 and z2 < -5


def test_tost_and_holm():
    assert ws.tost(0.0, 0.03, 30, 0.15) < 0.01
    assert ws.tost(0.2, 0.03, 30, 0.15) > 0.5
    h = ws.holm({"a": 0.01, "b": 0.04, "c": float("nan")})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04) and np.isnan(h["c"])


def test_robust_sigma_falls_back_on_flat_books():
    r = np.zeros(200)
    r[::10] = 1e-4
    assert ws.robust_sigma(r) > 0
    assert np.isnan(ws.robust_sigma(np.zeros(200)))


def _book(C, L=None, H=None, sig=1e-3, tick=0.01, lot=0.1):
    C = np.asarray(C, float).reshape(-1, 1)
    L = C.copy() if L is None else np.asarray(L, float).reshape(-1, 1)
    H = C.copy() if H is None else np.asarray(H, float).reshape(-1, 1)
    return wr.Book(["XUSDT"], pd.date_range("2026-12-05 01:00", periods=len(C), freq="1min", tz="UTC"), C, H, L, C,
                   np.array([sig]), np.array([C[0, 0]]), np.array([lot]), np.array([tick]), np.array([1e-4]),
                   np.array([0.0]), np.array([2.75e-4]), ["us_stock"], d_t1=np.zeros(1), t1_idx=0)


def test_fill_requires_trade_through_by_a_tick():
    # close 100; k=2 sigma=1e-3 -> bid floor(100*exp(-0.002)/0.01)*0.01 = 99.80
    bk = _book([100, 100, 100], L=[100, 99.80, 100])            # touches the bid but does not trade through
    r = wr.simulate(bk, wr.Strat("B1", "mid", 2.0, 2.0))
    assert r["fills"][0] == 0
    bk = _book([100, 100, 100], L=[100, 99.79, 100])            # one tick through -> filled at 99.80
    r = wr.simulate(bk, wr.Strat("B1", "mid", 2.0, 2.0))
    assert r["buys"][0] == 1 and r["inv_final"][0] == 1


def test_round_trip_pnl_and_exit_cost():
    # buy at 99.80 then sell at 100.21 (ceil of 100.2002) -> +0.41 * lot, zero maker fee, flat at the end
    bk = _book([100, 100, 100, 100], L=[100, 99.79, 100, 100], H=[100, 100, 100.22, 100])
    r = wr.simulate(bk, wr.Strat("B1", "mid", 2.0, 2.0, skew=0.0))
    assert r["inv_final"][0] == 0
    assert r["net"][0] == pytest.approx(0.41 * 0.1, abs=1e-9)
    # a long left at T_e pays half-spread + taker on the way out
    bk = _book([100, 100, 100], L=[100, 99.79, 100])
    r = wr.simulate(bk, wr.Strat("B1", "mid", 2.0, 2.0, skew=0.0))
    exp = -99.80 * 0.1 + 0.1 * 100 * (1 - (1e-4 + 2.75e-4))
    assert r["net"][0] == pytest.approx(exp, abs=1e-9)


def test_post_only_clamp_and_inventory_cap():
    # P_ref far above the price: the P_ref-centred bid would cross -> clamped one tick under the close
    bk = _book([100] * 10, L=[100] + [99.0] * 9)
    bk.p_ref[:] = 110.0
    r = wr.simulate(bk, wr.Strat("B2", "pref", 2.0, 2.0, skew=0.0))
    assert r["buys"][0] == wr.MAX_LOTS                            # capped at 3 lots


def test_touch_sensitivity_fills_at_the_quote():
    bk = _book([100, 100, 100], L=[100, 99.80, 100])            # touches the bid only
    assert wr.simulate(bk, wr.Strat("B1", "mid", 2.0, 2.0, through=False))["buys"][0] == 1
    assert wr.simulate(bk, wr.Strat("B1", "mid", 2.0, 2.0))["buys"][0] == 0


def test_with_sd_sigma_rescales_z():
    p = pd.DataFrame({"sig_w": [1e-6], "sig_w_sd": [1e-4], **{f"d_{k}": [0.01] for k in ("ws", "sat12", "t1", "te", "t_open")},
                      **{f"min_{k}": [100.0] for k in ("ws", "sat12", "t1", "te", "t_open")}})
    q = ws.with_sd_sigma(p)
    assert q.z_te.iloc[0] == pytest.approx(0.01 / (1e-4 * 10)) and q.sig_w_mad.iloc[0] == 1e-6


def test_dfa_and_rs_hurst_on_known_processes():
    from ai_trader.research import wkmm_hurst as wh
    rng = np.random.default_rng(1)
    iid = rng.standard_normal((300, 480))
    h = wh.dfa_h(iid, wh.SCALES[480])
    assert abs(np.mean(h) - 0.5) < 0.08
    anti = np.diff(rng.standard_normal((300, 481)), axis=1)      # over-differenced noise: strongly anti-persistent
    assert np.mean(wh.dfa_h(anti, wh.SCALES[480])) < 0.25
    e = rng.standard_normal((300, 480))
    pers = np.zeros_like(e)
    for i in range(1, 480):                                          # AR(1) returns, phi 0.8: persistent at short scales
        pers[:, i] = 0.8 * pers[:, i - 1] + e[:, i]
    assert np.mean(wh.dfa_h(pers, wh.SCALES[480])) > 0.75
    assert abs(np.mean(wh.rs_h(iid, wh.SCALES[480])) - 0.5) < 0.15
    assert np.isnan(wh.dfa_h(np.zeros((1, 120)), wh.SCALES[120]))[0]


def test_h_local_is_point_in_time_and_held():
    from ai_trader.research import wkmm_hurst as wh
    rng = np.random.default_rng(2)
    C = np.exp(np.cumsum(rng.standard_normal((400, 2)) * 1e-3, axis=0))
    h = wh.h_local(C, 120)
    assert np.isnan(h[:120]).all() and np.isfinite(h[120]).all()
    assert (h[120:135] == h[120]).all()
    C2 = C.copy()
    C2[121:] *= 1.5                                              # changing the future cannot change H at minute 120
    assert wh.h_local(C2, 120)[120, 0] == h[120, 0]


def test_hurst_gate_reduce_only():
    bk = _book([100] * 6, L=[100] + [99.0] * 5, H=[100] + [101.0] * 5)
    gate = np.ones((6, 1), bool)
    r = wr.simulate(bk, wr.Strat("DH", "mid", 2.0, 2.0, gate=gate))
    assert r["fills"][0] == 0                                    # flat + gate on -> no quotes
    gate[0] = False                                              # first minute open: buys and sells both possible
    r = wr.simulate(bk, wr.Strat("DH", "mid", 2.0, 2.0, skew=0.0, gate=gate))
    assert r["inv_final"][0] == 0
