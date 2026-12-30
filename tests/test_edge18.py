"""Offline tests for EDGE18 (synthetic arrays only; no lake, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.edge18 import common as C
from ai_trader.research.edge18 import fade as F


def _org(n_org: int, E: float = 100.0, sigma: float = 0.01) -> dict:
    return {"o": np.arange(n_org, dtype=np.int64) * C.M5 * 12, "E": np.full(n_org, E), "sigma": np.full(n_org, sigma),
            "i": np.arange(n_org, dtype=np.int64) * 12 + 1}


def test_tick_frac_dated_table():
    tab = [[0, 0.5], [1000, 0.1]]
    r = F.tick_frac(np.array([0, 999, 1000, 5000]), np.array([100.0, 100.0, 50.0, 50.0]), tab)
    assert np.allclose(r, [0.005, 0.005, 0.002, 0.002])
    assert np.allclose(F.tick_frac(np.array([-5]), np.array([10.0]), tab), [0.05])


def test_fill_needs_trade_through():
    # one origin, flat path at log(100); the long stop is at 100 exp(-0.04); limit 1 tick below; fill needs 1 more tick
    n = 400
    lv = np.log(100.0)
    H = np.full(n, lv)
    L = np.full(n, lv)
    org = _org(1)
    stop = lv - 4 * 0.01
    dt = np.array([0.001])
    L2 = L.copy()
    L2[50] = stop - 0.001 + 1e-9          # touches the limit: no fill (a touch never fills)
    u = F.fills(H, L2, org, np.array([lv]), dt, 4.0, hz_bars=288)
    assert len(u["o"]) == 1 and not u["has_fill"][0] and u["j"][0] == 49
    L3 = L2.copy()
    L3[80] = stop - 0.002 - 1e-9          # trades through by a tick: fill at bar offset 79, price = limit
    u = F.fills(H, L3, org, np.array([lv]), dt, 4.0, hz_bars=288)
    assert u["has_fill"][0] and u["f"][0] == 79 and u["j"][0] == 49
    assert u["lim"][0] == pytest.approx(stop - 0.001)


def test_short_side_mirror():
    n = 400
    lv = np.log(100.0)
    H = np.full(n, lv)
    L = np.full(n, lv)
    H[10] = lv + 0.04 + 0.002 + 1e-9
    u = F.fills(H, L, _org(1), np.array([lv]), np.array([0.001]), 4.0, hz_bars=288)
    assert len(u["o"]) == 1 and u["side"][0] == -1 and u["f"][0] == 9 and u["lim"][0] == pytest.approx(lv + 0.041)


def test_pnl_bp_fees_and_sign():
    Cl = np.log(np.array([100.0, 100.0, 100.0, 101.0]))
    lim = np.array([np.log(100.0), np.log(100.0)])
    side = np.array([1, -1])
    fb = np.array([0, 0])
    y = F.pnl_bp(Cl, fb, lim, side, 3, 2.0, 5.5)
    assert y[0] == pytest.approx(100.0 - 2.0 - 5.5 * 1.01)
    assert y[1] == pytest.approx(-100.0 - 2.0 - 5.5 * 1.01)
    assert F.pnl_bp(Cl, fb, lim, side, 0, 2.0, 5.5) == pytest.approx([-7.5, -7.5])


def test_rule():
    assert F.rule(1.0, 0.1, 2.0) == "supports"
    assert F.rule(-1.0, -2.0, -0.1) == "contradicts"
    assert F.rule(0.5, -0.1, 1.0) == "inconclusive"
    assert F.rule(float("nan"), 0, 0) == "inconclusive"


def test_era_test_detects_clear_positive_and_null():
    rng = np.random.default_rng(1)
    day = np.repeat(np.arange(300), 10)
    y = rng.standard_normal(3000) * 5 + 3.0
    assert F.era_test(y, day)["verdict"] == "supports"
    y0 = rng.standard_normal(3000) * 5 - 3.0
    assert F.era_test(y0, day)["verdict"] == "contradicts"
    assert F.era_test(y[:10], day[:10])["verdict"] == "inconclusive"


def test_martingale_fill_loses_fee_and_tick():
    """PS-1(d) in miniature: on a Brownian-bridge martingale the resting-limit fade's mean net is about -(fees + 1 tick)."""
    from ai_trader.research.redata import wick as W

    rng = np.random.default_rng(7)
    n = 60_000
    var = np.full(n, 0.002 ** 2)
    H, L, Cl = W.sim_path(var, rng, 0)
    n_org = (n - 400) // 12
    org = _org(n_org, sigma=0.004)
    logE = Cl[org["i"] - 1]
    dt = np.full(n_org, 0.0002)
    u = F.fills(H, L, org, logE, dt, 4.0, hz_bars=288)
    m = u["has_fill"]
    fb = u["i"] + np.maximum(u["f"], 0)
    y = F.pnl_bp(Cl, fb[m], u["lim"][m], u["side"][m], 3)
    assert m.sum() > 500
    assert abs(y.mean() - (-(2.0 + 5.5) - 2.0)) < 3.0


def test_guard_refuses_outside_paths(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "edge18" / "x.json")
