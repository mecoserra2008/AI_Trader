"""WKMMR: rule R (sell only above P_ref, buy only below), gates, exits (synthetic books; no data files needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research import wkmmr_run as rr
from ai_trader.research import wkmmr_sim as rs
from ai_trader.research.wkmm_replay import Book


def _book(C: np.ndarray, p_ref: float = 100.0, sig: float = 0.001, tick: float = 0.01, lot: float = 0.1,
          wick: float = 0.0) -> Book:
    C = np.asarray(C, float).reshape(-1, 1)
    idx = pd.date_range("2026-01-03", periods=len(C), freq="1min", tz="UTC")
    return Book(["TESTUSDT"], idx, C.copy(), C + wick, C - wick, C.copy(), np.array([sig]), np.array([p_ref]),
                np.array([lot]), np.array([tick]), np.array([0.0001]), np.array([0.0]), np.array([2.75e-4]), ["us_stock"],
                t1_idx=len(C) // 2)


def test_level_index():
    x = np.array([0, -1, -2, -3, 1, 2, 3])
    assert list(rs.level_index(x, 1, -1)) == [1, 2, 3, 4, 1, 1, 1]
    assert list(rs.level_index(x, 1, +1)) == [1, 1, 1, 1, 2, 3, 4]
    assert list(rs.level_index(x, 3, -1)) == [1, 1, 1, 2, 1, 1, 1]


def test_never_sells_below_or_buys_above_pref():
    rng = np.random.default_rng(3)
    C = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 3000)))
    bk = _book(C, wick=0.05)
    for cfg in rs.CONFIGS:
        r = rs.simulate(bk, cfg)
        for (_m, _j, side, px, *_r) in r["fill_log"]:
            assert (side < 0 and px > 100.0) or (side > 0 and px < 100.0)
        assert abs(r["inv_final"][0]) <= 3


def test_ladder_inventory_short_above_long_below():
    # up through S1 and S2, then down through B1 and B2 (L = 3, m = 1, D = 4 sigma = 0.4 %)
    cfg = rs.Cfg(4.0, 3, 1)
    up = list(np.linspace(100, 101.0, 200))
    down = list(np.linspace(101.0, 99.0, 400))
    bk = _book(up + down, wick=0.02)
    r = rs.simulate(bk, cfg, keep_path=True)
    p = r["path"][:, 0]
    assert p.min() <= -2 and p[:200].min() <= -2           # short above P_ref
    assert p[-1] >= 2                                         # long below P_ref
    sells = [px for (_m, _j, s, px, *_r) in r["fill_log"] if s < 0]
    buys = [px for (_m, _j, s, px, *_r) in r["fill_log"] if s > 0]
    assert min(sells) >= r["S"][0, 0] and max(buys) <= r["B"][0, 0]


def test_reduce_only_gate_blocks_adds():
    rng = np.random.default_rng(5)
    C = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 2000)))
    bk = _book(C, wick=0.05)
    T = len(C)
    ro = np.ones((T, 1), bool)
    r = rs.simulate(bk, rs.Cfg(4.0, 3, 1), ro, ro)
    assert r["fills"][0] == 0


def test_e2_equals_e1_without_price_and_reprices_with_one():
    bk = _book(list(np.linspace(100, 101.0, 300)), wick=0.02)
    cfg = rs.Cfg(4.0, 1, 3)
    r = rs.simulate(bk, cfg, p_e2=np.array([np.nan]))
    assert np.allclose(r["net"], r["net_e2"])
    r2 = rs.simulate(bk, cfg, p_e2=np.array([100.0]))
    assert r2["inv_final"][0] < 0 and r2["net_e2"][0] > r2["net"][0]   # short, price back at P_ref at the flatten time


def test_fn_and_fnrev_gates():
    T, N = 100, 3
    inp = {"T": T, "N": N, "gri_ws": 0.2, "gri_t1": 1.2, "asset_ws": np.array([np.nan, 2.5, 0.0]),
           "asset_t1": np.array([np.nan, np.nan, 0.0]), "zws": np.array([0.5, 0.1, 3.5]), "t1_idx": 40,
           "zws_xc": [0.1, np.nan], "zt1_xc": [0.2, 0.3]}
    rb, ra, info = rr.fn_gates(inp, (1.0, 2.0, 3.0))
    assert rb[:, 1].all() and rb[:, 2].all()                 # asset news / jump at ws: skipped
    assert not rb[:40, 0].any() and rb[40:, 0].all()          # Saturday GDELT >= 1: reduce-only from t1
    rb, ra, info = rr.fnrev_gates(inp)
    assert info["event_start"] == "t1" and rb[:40].all() and not rb[40:].any()
    rb, ra, info = rr.fn_gates(inp, (None, None, None))
    assert not rb.any()


def test_fm_gates_sides():
    T, N = 80, 1
    C = np.r_[np.full(40, 100.0), np.linspace(100, 102, 40)].reshape(-1, 1)
    r15 = np.full((T, N), np.nan)
    r15[15:] = np.log(C[15:] / C[:-15])
    inp = {"T": T, "N": N, "H": np.full((T, N), 0.4), "r15": r15, "dz": np.full((T, N), np.nan)}
    rb, ra, _ = rr.fm_gates(inp, (None, 1.0, None), np.array([0.001]), np.array([100.0]), C)
    assert ra[-1, 0] and not rb[-1, 0]                        # rally: no new shorts
    rb, ra, _ = rr.fm_gates(inp, (0.3, None, None), np.array([0.001]), np.array([100.0]), C)
    assert rb.all() and ra.all()


def test_candidate_counts():
    assert len(rs.CONFIGS) == 12 and len(rr.FN_CANDS) == 17 and len(rr.FM_CANDS) == 11
