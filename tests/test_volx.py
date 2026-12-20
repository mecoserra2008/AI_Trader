"""VOLX unit tests: Deribit fee cap, delivery fee, hedge mechanics, P&L identities, CVaR, selection statistics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research import volx_core as C


def test_option_fee_cap_per_leg():
    S = 50_000.0
    # 0.03 % of the underlying = 15 USD binds when the option is expensive
    assert C.option_fee(S, 1_000.0) == pytest.approx(15.0)
    # cheap option: 12.5 % of its price binds (price 80 -> 10 USD < 15)
    assert C.option_fee(S, 80.0) == pytest.approx(10.0)
    # boundary: 12.5 % x 120 = 15 = 0.03 % x 50k
    assert C.option_fee(S, 120.0) == pytest.approx(15.0)
    assert C.option_fee(S, 0.0) == 0.0
    # one leg each: a straddle pays the fee on both legs
    assert C.option_fee(S, 900.0) + C.option_fee(S, 40.0) == pytest.approx(15.0 + 5.0)


def test_delivery_fee():
    assert C.delivery_fee(50_000.0, 0.0) == 0.0                         # OTM leg pays nothing
    assert C.delivery_fee(50_000.0, 2_000.0) == pytest.approx(7.5)      # 0.015 % x 50k
    assert C.delivery_fee(50_000.0, 40.0) == pytest.approx(5.0)         # capped at 12.5 % of the value


def test_hedge_mirror_and_schedule():
    S = np.array([100.0, 101, 99, 102, 98, 100, 103, 97, 100])
    h4 = C.hedge_path(S, 100.0, 0.8, len(S[:-1]) / 24, 4)
    h1 = C.hedge_path(S, 100.0, 0.8, len(S[:-1]) / 24, 1)
    # rebalanced only at k = 0 and 4
    assert np.all(h4["pos"][:4] == h4["pos"][0]) and np.all(h4["pos"][4:] == h4["pos"][4])
    assert h4["cum_cost"][-1] < h1["cum_cost"][-1]                      # fewer trades, lower cost
    # P&L = sum pos x dS
    assert h4["cum_pnl"][-1] == pytest.approx(float(np.sum(h4["pos"] * np.diff(S))))


def test_straddle_long_short_identity():
    """long + short = -(round-trip spread) - fees - 2 x delivery - 2 x hedge costs (funding cancels)."""
    rng = np.random.default_rng(1)
    S = 100 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.01, 24)]))
    e = {"S0": 100.0, "K": 100.0, "iv": 0.6, "mid_C": 1.3, "mid_P": 1.2, "half_C": 0.02, "half_P": 0.03}
    f_ms = np.array([8 * C.H_MS], dtype=np.int64)
    f_rate = np.array([0.0001])
    p = C.straddle_pnl(e, S, 0, f_ms, f_rate, 1.0, 4)
    spread = 2 * (0.02 + 0.03)
    tot = p["long"] + p["short"]
    assert tot == pytest.approx(-spread - p["fee_long"] - p["fee_short"] - 2 * p["deliv"] - 2 * p["hedge_cost"])
    assert len(p["marks_long"]) == 1 and p["marks_long"][-1] == p["long"]


def test_funding_sign():
    pos = np.array([1.0, 1.0])
    S = np.array([100.0, 100.0, 100.0])
    cum = C.funding_path(pos, S, 0, np.array([C.H_MS]), np.array([0.001]))
    assert cum[-1] == pytest.approx(0.1)                                 # long pays a positive rate


def test_perp_path_requires_complete_grid():
    ms = np.arange(0, 30) * C.H_MS
    op = np.arange(30, dtype=float)
    assert len(C.perp_path(ms, op, 0, 1.0)) == 25
    assert C.perp_path(np.delete(ms, 5), np.delete(op, 5), 0, 1.0) is None


def test_cvar():
    x = np.array([-10.0, -5, 0, 1, 2, 3, 4, 5, 6, 7])
    assert C.cvar(x, 0.9) == -10.0
    assert C.cvar(x, 0.8) == -7.5


def test_gap_loss_positive_for_short():
    assert C.gap_loss_pct(50_000, 1.0, 7, -0.3, 2.0) > 15


def test_half_tick_floor():
    from ai_trader.research import volx_data as D

    m = {"beta": [math.log(1e-6), 0, 0, 0]}
    # a tiny model share is floored at half a tick (0.0005 coin above 0.005 coin)
    assert D.half_from_model(m, 500.0, 50_000.0, 0.0, 7, 0.5) == pytest.approx(0.5 * 0.0005 * 50_000)
    assert D.tick_coin(0.004) == 0.0001 and D.tick_coin(0.005) == 0.0005


def test_signal_and_weekly():
    import polars as pl
    from datetime import date

    from ai_trader.research import volx_run as R

    t = pl.DataFrame({"entry": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 9)], "iv": [0.5, 0.5, 0.5],
                      "rvhat": [0.55, 0.45, 0.51], "long_pct": [1.0, 2.0, 3.0], "short_pct": [-1.0, -2.0, -3.0],
                      "segment": ["llm_in_sample"] * 3})
    s = R.apply_signal(t, 0.04)
    assert s["side"].to_list() == [1, -1]
    assert s["net_pct"].to_list() == [1.0, -2.0]
