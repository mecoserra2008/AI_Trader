"""Offline tests for XVBASIS (src/ai_trader/research/xvbasis): leg attribution, Bybit share, venue minute validity, the
proxy-presence rule, the hourly sigma for the R-cost arm, the TRT-BASISCTR rule, power functions and the write guard."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.xvbasis import common as C


def test_legs_bybit_cheap_bybit_moves_up():
    # venue rich by 10 bp (exc > 0); Bybit rises 3 bp, the venue falls 7 bp: the gap closes fully
    L = C.legs([5.0], [10.0], [0.0], [100.0], [100.0 * math.exp(3e-4)])
    assert L["C_by"][0] == pytest.approx(3.0, abs=1e-9)
    assert L["C_v"][0] == pytest.approx(7.0, abs=1e-9)
    assert L["closure"][0] == pytest.approx(10.0, abs=1e-12)


def test_legs_bybit_rich_and_widening():
    # Bybit rich (exc < 0): Bybit falls 4 bp -> positive Bybit leg; the gap 10 -> 0 closes
    L = C.legs([-5.0], [-10.0], [0.0], [100.0], [100.0 * math.exp(-4e-4)])
    assert L["C_by"][0] == pytest.approx(4.0, abs=1e-9)
    assert L["closure"][0] == pytest.approx(10.0, abs=1e-12)
    # Bybit moving away (exc > 0, Bybit falls 2 bp while the gap widens 10 -> 12): negative leg and negative closure
    W = C.legs([5.0], [10.0], [12.0], [100.0], [100.0 * math.exp(-2e-4)])
    assert W["C_by"][0] == pytest.approx(-2.0, abs=1e-9)
    assert W["closure"][0] == pytest.approx(-2.0, abs=1e-12)


def test_legs_identity_and_missing():
    rng = np.random.default_rng(1)
    n = 200
    exc = rng.normal(0, 8, n)
    bt, bh = rng.normal(0, 10, n), rng.normal(0, 10, n)
    mt = 100 * np.exp(rng.normal(0, 0.01, n))
    mh = mt * np.exp(rng.normal(0, 5e-4, n))
    L = C.legs(exc, bt, bh, mt, mh)
    assert np.allclose(L["closure"], np.sign(exc) * (bt - bh), atol=1e-9)
    M = C.legs([1.0], [1.0], [np.nan], [1.0], [1.0])
    assert np.isnan(M["closure"][0])


def test_consensus_legs():
    # three consensus venues all 2 bp above Bybit at t and 0 at t + h: Bybit rose 2 bp relative to the market
    Bt = np.array([[2.0, 2.0, 2.0, np.nan]])
    Bh = np.array([[0.0, 0.0, 0.0, 5.0]])
    R = C.consensus_legs([5.0], [10.0], [0.0], Bt, Bh)
    assert R["n_consensus"][0] == 3
    assert R["C_by_rel"][0] == pytest.approx(2.0)
    assert R["C_v_rel"][0] == pytest.approx(8.0)
    assert R["closure_rel"][0] == pytest.approx(10.0)
    # only two valid venues -> NaN at the default minimum of 3, a value at min_n = 2
    R2 = C.consensus_legs([5.0], [10.0], [0.0], Bt[:, :2], Bh[:, :2])
    assert np.isnan(R2["C_by_rel"][0])
    assert C.consensus_legs([5.0], [10.0], [0.0], Bt[:, :2], Bh[:, :2], min_n=2)["C_by_rel"][0] == pytest.approx(2.0)
    # consensus unchanged relative to Bybit: the whole closure is the venue's leg
    R3 = C.consensus_legs([-5.0], [-10.0], [-4.0], np.array([[1.0, 3.0, 2.0]]), np.array([[1.5, 2.5, 2.0]]))
    assert R3["C_by_rel"][0] == pytest.approx(0.0)
    assert R3["closure_rel"][0] == pytest.approx(6.0)               # venue cheap (b -10 -> -4): the gap closes 6 bp


def test_bybit_share():
    assert C.bybit_share([1.0, 2.0], [1.0, 2.0])["S"] is None            # no closure strictly above 2 bp
    s = C.bybit_share([1.0, 3.0, np.nan], [4.0, 6.0, 5.0])
    assert s["n"] == 2 and s["S"] == pytest.approx(0.4)


def test_venue_minutes_validity():
    mn, cl, n3 = C.venue_minutes(np.array([0, 60_000, 120_000, 180_000]), np.array([1.0, np.nan, 0.0, 2.0]))
    assert list(mn) == [0, 1, 2, 3]
    assert list(n3) == [20, 0, 0, 20]
    assert np.isnan(cl[1]) and np.isnan(cl[2]) and cl[3] == 2.0


def test_venue_bins_short_series_empty():
    vb = C.venue_bins(np.arange(500) * C.MIN, np.ones(500), 500 * C.MIN, "x")
    assert len(vb["bin_ms"]) == 0


def test_proxy_presence_rule():
    from ai_trader.research.xvbasis.d3xv import _has_recent_cluster_capable

    t = lambda m: datetime.fromtimestamp(m * 60, UTC)  # noqa: E731
    liq = pl.DataFrame({"symbol": ["ZECUSDT"] * 4 + ["KAVAUSDT"] * 2,
                        "event_ts": [t(1000), t(1000), t(1000), t(1500), t(1000), t(1000)]}).with_columns(pl.col("event_ts").dt.cast_time_unit("ms"))
    grid = np.array([999, 1000, 1001, 1420, 1421, 2000])
    z = _has_recent_cluster_capable(liq, "ZECUSDT", grid)
    # minute 1000 holds 3 prints: on in (1000, 1420], off at 1000 itself (prints in the current minute are not yet known) and after 1420
    assert list(z) == [False, False, True, True, False, False]
    assert not _has_recent_cluster_capable(liq, "KAVAUSDT", grid).any()       # only 2 prints in a minute
    assert not _has_recent_cluster_capable(liq, "RAREUSDT", grid).any()


def test_sigma_1h():
    from ai_trader.research.xvbasis.legs import sigma_1h

    n = 24 * 60 * 10
    lm = np.log(100.0) + np.cumsum(np.where(np.arange(n) % 60 == 0, 1e-3, 0.0))
    lm[0] = np.log(100.0)
    s = sigma_1h(lm, np.array([n - 1, 30]))
    assert s[0] == pytest.approx(0.0, abs=1e-6)          # every hourly return is exactly 10 bp
    assert np.isnan(s[1])                                # too little history


def test_ctr_rule():
    from ai_trader.research.v1ccost.common import trait_test
    from ai_trader.research.xvbasis.ctr import ctr_rule

    rng = np.random.default_rng(3)
    n = 40
    a = rng.normal(size=n)
    b = a + 0.2 * rng.normal(size=n)
    m1, m2 = rng.normal(size=n), rng.normal(size=n)
    r = ctr_rule(trait_test(a, b, m1, m2, rho_min=C.RHO_H0))
    assert r["pass_rule"] and not r["contra_rule"] and r["p_gt_h0_fisher"] < 0.05
    r0 = ctr_rule(trait_test(a, rng.normal(size=n), m1, m2, rho_min=C.RHO_H0))
    assert not r0["pass_rule"]


def test_power_functions():
    assert C.power_ratio(2.0, 0.1, 1.5429) > 0.9
    assert C.power_ratio(1.0, 0.1, 1.5429) < 0.01
    assert C.power_mean(3.0, 0.2, 1.0, 2.0) > 0.99
    assert C.power_mean(2.0, 0.2, 1.0, 2.0) == pytest.approx(0.5, abs=1e-9)
    assert C.power_trait(0.9, 37) > C.power_trait(0.6, 37) > C.power_trait(0.4, 37)


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
