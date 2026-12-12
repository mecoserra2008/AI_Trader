"""Tests for block WKMMF (grid simulator, side-gated MM copy, VPIN / BVC / Kyle lambda / IMC filters)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmf_sim as sim
from ai_trader.research import wkmmf_ticks as wt


def _book(C: np.ndarray, H=None, L=None, sig=5e-4, tick=0.01, lot=1.0, pref=None) -> wr.Book:
    T, N = C.shape
    H = C if H is None else H
    L = C if L is None else L
    return wr.Book([f"S{j}USDT" for j in range(N)], pd.date_range("2026-08-01", periods=T, freq="1min"), C.copy(), H, L, C,
                   np.full(N, sig), np.full(N, C[0, 0] if pref is None else pref), np.full(N, lot), np.full(N, tick),
                   np.full(N, 1e-4), np.zeros(N), np.full(N, 2.75e-4), ["us_stock"] * N)


def _rw(T=600, N=3, seed=0, vol=6e-4):
    rng = np.random.default_rng(seed)
    C = 10 * np.exp(np.cumsum(rng.standard_normal((T, N)) * vol, axis=0))
    C = np.round(C, 2)
    H = np.round(C * np.exp(np.abs(rng.standard_normal((T, N))) * vol), 2)
    L = np.round(C * np.exp(-np.abs(rng.standard_normal((T, N))) * vol), 2)
    return C, np.maximum(H, C), np.minimum(L, C)


def test_mm_copy_matches_wkmm_simulate():
    C, H, L = _rw()
    bk = _book(C, H, L)
    for kb, ka in ((3.0, 3.0), (np.array([1.0, 2.0, 4.0]), np.array([4.0, 0.5, 2.0]))):
        a = wr.simulate(bk, wr.Strat("x", "mid", kb, ka))
        b = sim.simulate_mm(bk, kb, ka)
        assert np.allclose(a["net"], b["net"]) and np.allclose(a["fills"], b["fills"])


def test_gate_reduce_only():
    C, H, L = _rw(seed=3)
    bk = _book(C, H, L)
    g = np.ones_like(C, dtype=bool)
    r = sim.simulate_mm(bk, 1.0, 1.0, gate_bid=g, gate_ask=g)
    assert r["fills"].sum() == 0                     # flat book, everything gated -> no fills
    r = sim.simulate_mm(bk, 1.0, 1.0, gate_bid=g)    # bids gated: can only sell first, then buy back to flat
    assert np.all(r["inv_final"] <= 0)


def test_grid_round_trip_earns_spacing():
    # price oscillates 100 <-> 99.5 with wide bars; geometric grid with 25 bp spacing anchored at 100
    T = 200
    base = np.where((np.arange(T) // 10) % 2 == 0, 100.0, 99.5)
    C = base[:, None]
    H = (base + 0.05)[:, None]
    L = (base - 0.05)[:, None]
    bk = _book(C, H, L, pref=100.0)
    g = sim.Grid("g", shape="arith", spacing="bp", size=25.0, anchor="pref")
    r = sim.simulate_grid(bk, g)
    assert r["fills"][0] >= 4
    assert r["net"][0] > 0                           # buys at 99.75 and sells at 100 (one spacing per round trip)
    assert abs(r["inv_final"][0]) <= wr.MAX_LOTS


def test_grid_no_fill_without_trade_through():
    T = 100
    C = np.full((T, 1), 100.0)
    bk = _book(C, pref=100.0)
    r = sim.simulate_grid(bk, sim.Grid("g", spacing="bp", size=10.0))
    assert r["fills"].sum() == 0


def test_grid_caps_and_recentre():
    T = 300
    C = np.linspace(100, 90, T)[:, None]             # steady fall: grid accumulates, then recentres
    bk = _book(np.round(C, 2), np.round(C + 0.02, 2), np.round(C - 0.3, 2), pref=100.0, lot=0.1)
    r0 = sim.simulate_grid(bk, sim.Grid("a", spacing="bp", size=25.0, risk="none"))
    r1 = sim.simulate_grid(bk, sim.Grid("b", spacing="bp", size=25.0, risk="recentre"))
    assert r0["inv_final"][0] <= wr.MAX_LOTS and r0["buys"][0] == wr.MAX_LOTS
    assert r1["n_recentre"][0] >= 1


def test_grid_shapes_close_for_small_moves():
    C, H, L = _rw(seed=5, vol=3e-4)
    bk = _book(C, H, L)
    a = sim.simulate_grid(bk, sim.Grid("a", shape="arith", spacing="sigma", size=3.0))
    b = sim.simulate_grid(bk, sim.Grid("b", shape="geom", spacing="sigma", size=3.0))
    assert abs(a["fills"].sum() - b["fills"].sum()) <= 0.1 * max(a["fills"].sum(), 1) + 2


def test_vpin_buckets_extremes_and_split():
    tm = np.arange(100)
    usd = np.full(100, 10.0)
    d, v = wf.vpin_buckets(tm, usd, usd.copy(), 20.0, 5)          # all buys
    assert np.allclose(v[4:], 1.0) and np.isnan(v[:4]).all()
    buy = np.where(tm % 2 == 0, 10.0, 0.0)                         # alternating, bucket = one buy + one sell
    d, v = wf.vpin_buckets(tm, usd, buy, 20.0, 5)
    assert np.allclose(v[4:], 0.0)
    d, v = wf.vpin_buckets(np.array([0, 1]), np.array([15.0, 15.0]), np.array([15.0, 0.0]), 10.0, 1)
    assert np.allclose(v, [1.0, 0.0, 1.0])                         # trade 1 split 10 / 5 across buckets 1-2
    assert list(d) == [0, 1, 1]


def test_at_minutes_point_in_time():
    out = wf.at_minutes(np.array([2, 5]), np.array([0.3, 0.7]), 8)
    assert np.isnan(out[:2]).all() and out[2] == 0.3 and out[4] == 0.3 and out[5] == 0.7


def test_kyle_recovers_lambda():
    rng = np.random.default_rng(1)
    q = rng.standard_normal(500)
    r = 0.8 * q + 0.1 * rng.standard_normal(500)
    lam = wf.kyle(r, q, 60)
    assert abs(np.nanmedian(lam[100:]) - 0.8) < 0.05 and np.isnan(lam[:29]).all()


def test_tick_features_tfi_and_tox():
    fri = pd.Timestamp("2026-08-07").date()
    t0, _ = wt.window(fri)
    n = 600
    ts = (t0.value // 1000) + np.arange(n) * 30_000_000            # one trade every 30 s
    side = np.ones(n, dtype=np.int8)
    price = 100 + 0.01 * np.arange(n)                              # buyers push price up: informed takers
    tk = pd.DataFrame({"ts_us": ts, "side": side, "qty": 1.0, "price": price, "usd": price, "rpi": 0})
    f = wf.tick_features(tk, fri, vb=500.0, sig=1e-4)
    assert np.nanmax(f["tfi15"]) == 1.0
    assert np.nanmean(f["tox60"][100:250]) > 0
    assert np.isfinite(f["vpin50"]).any()


def test_imc_filters_shapes():
    from ai_trader.research import wkmmf_run as wrun
    C, H, L = _rw(T=400, seed=2)
    bk = _book(C, H, L, sig=6e-4)
    m = wrun.imc_filters(bk)
    assert m["vr2"].shape == C.shape and np.isnan(m["vr2"][:61]).all()
    assert 0.7 < np.nanmedian(m["vr2"]) < 1.3
    assert abs(m["volx"][0, 0] - 1.0) < 1e-9


def test_refuse_spy():
    assert wt.refuse_spy(["SPYUSDT", "NVDAUSDT", "spyx"]) == ["NVDAUSDT"]
