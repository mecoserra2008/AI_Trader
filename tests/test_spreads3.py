"""SPREADS3: universe integrity, cost inputs, half-life and the carry component (synthetic data only, no files)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_trader.research.spreads3 import panels as PN
from ai_trader.research.spreads3 import stats as ST
from ai_trader.research.spreads3 import universe as U


def test_universe_integrity():
    assert len(U.C) == 40 and len({c.pid for c in U.C}) == 40
    for c in U.C:
        assert c.mechanism and c.friction and c.venue
        assert not {c.a, c.b} & U.FORBIDDEN and "SPY" not in (c.a + c.b).replace("SPYU", "")
        assert c.src in ("yfd", "h1", "bybit5")
    assert sum(c.control for c in U.C) == 1
    r = U.ranked()
    assert [c.score for c in r] == sorted((c.score for c in r), reverse=True)


def test_tick_floor_and_tiers():
    idx = pd.date_range("2025-01-01", periods=200, freq="B")
    tw = pd.DataFrame({"close": 1000.0, "volume": 1e7, "high": 1005.0, "low": 995.0}, index=idx)
    assert abs(PN.tier_half_spread("2330.TW", tw, 1 / 32) - 25.0) < 1e-9  # 5 TWD tick on 1,000 TWD
    us = pd.DataFrame({"close": 100.0, "volume": 2e7, "high": 101.0, "low": 99.0}, index=idx)  # $2 B a day
    assert PN.tier_half_spread("IVV", us) == 0.5
    thin = us.assign(volume=2e4)  # $2 M a day
    assert PN.tier_half_spread("LEN-B", thin) == 7.5
    assert PN.tier_half_spread("USDC-USD", us) == 0.5


def test_abdi_ranaldo_recovers_a_bounce():
    rng = np.random.default_rng(0)
    n, s = 600, 0.002  # true full spread 20 bp
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    close = mid * (1 + s / 2 * rng.choice([-1, 1], n))
    df = pd.DataFrame({"close": close, "high": np.maximum(mid * 1.004, close), "low": np.minimum(mid * 0.996, close)},
                      index=pd.date_range("2020-01-01", periods=n, freq="B"))
    hs = PN.abdi_ranaldo_bp(df)
    assert 3.0 < hs < 25.0  # noisy estimator: right order of magnitude (true half-spread 10 bp)


def test_half_life_ar1():
    rng = np.random.default_rng(1)
    phi, n = 0.9, 5000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    hl = ST.half_life(x)
    assert abs(hl["hl"] - math.log(0.5) / math.log(phi)) < 1.0
    assert hl["lo"] < hl["hl"] < hl["hi"]
    rw = ST.half_life(np.cumsum(rng.normal(size=n)))
    assert not np.isfinite(rw["hi"])
    noise = ST.half_life(rng.normal(size=n))  # white noise (asynchronous-close noise): b ~ -1, reverts within a bar
    assert noise["hl"] < 0.5 and noise["lo"] == 0.0


def test_carry_matrix_borrow_on_short_leg():
    from types import SimpleNamespace

    from ai_trader.research.spreads3.study import carry_matrix

    n = 30
    idx = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    p = SimpleNamespace(day=np.arange(n))
    P = SimpleNamespace(p=p, carry=(0.0, 0.10, 0.0, 0.0), dt_years=PN._dt_years(idx))
    tr = np.array([[2.0, 12.0, -1.0, -1.0, 30.0]])  # short A from bar 3 (fill) to bar 12: held bars 4..12
    Mx = carry_matrix(P, tr, np.arange(n))
    held = 12 - (2 + 1)
    assert abs(Mx.sum() - (-1e4 * 0.10 * held / 365.25)) < 1e-9
    tr_long = tr.copy()
    tr_long[0, 2] = 1.0  # long A, short B (B borrow 0 here)
    assert carry_matrix(P, tr_long, np.arange(n)).sum() == 0.0
