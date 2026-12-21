"""OPTX: Deribit fees, standard margin, contract rules, the smile, the multi-leg hedge, book statistics and the forward
paper cycle's pure logic (registered block OPTX, commit 3c12936)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research import optx_core as C
from ai_trader.research import optx_forward as F

BETA = [-3.771183781603284, 22.206624953358144, -0.8207702256574905, -1.0136316739129896]
FIT = {"atm_7": 0.50, "rr25_7": -0.04, "bf25_7": 0.02, "atm_30": 0.55, "rr25_30": -0.03, "bf25_30": 0.025,
       "atm_90": 0.60, "rr25_90": -0.02, "bf25_90": 0.03}


# ---------------------------------------------------------------- fees
def test_option_fee_cap_and_rate():
    assert C.option_fee(100_000, 5_000) == pytest.approx(30.0)              # 0.03 % x S
    assert C.option_fee(100_000, 100) == pytest.approx(12.5)                # capped at 12.5 % of the price
    assert C.option_fee(100_000, 0) == 0.0


def test_delivery_fee_itm_only_and_cap():
    assert C.delivery_fee(100_000, 0.0) == 0.0
    assert C.delivery_fee(100_000, 10_000) == pytest.approx(15.0)           # 0.015 % x S_T
    assert C.delivery_fee(100_000, 40) == pytest.approx(5.0)                # 12.5 % of the value


# ---------------------------------------------------------------- margin
def test_short_call_im_mm():
    # ATM: max(0.15, 0.10) x S + mark
    assert C.im_short("C", 100_000, 100_000, 2_000) == pytest.approx(17_000)
    # 10 % OTM call: max(0.15 - 0.10, 0.10) = 0.10
    assert C.im_short("C", 100_000, 110_000, 500) == pytest.approx(10_500)
    # 3 % OTM: 0.12
    assert C.im_short("C", 100_000, 103_000, 1_000) == pytest.approx(13_000)
    assert C.mm_short("C", 100_000, 110_000, 500) == pytest.approx(8_000)


def test_short_put_im_mm():
    # ATM put: max(0.15 S, 0.10 K) + mark
    assert C.im_short("P", 100_000, 100_000, 2_000) == pytest.approx(17_000)
    # 20 % OTM put: max((0.15 - 0.20) S, 0.10 K) = 0.10 x 80k
    assert C.im_short("P", 100_000, 80_000, 100) == pytest.approx(8_100)
    # MM uses min(S, K)
    assert C.mm_short("P", 100_000, 80_000, 100) == pytest.approx(0.075 * 80_000 + 100)
    assert C.mm_short("P", 100_000, 120_000, 20_000) == pytest.approx(0.075 * 100_000 + 20_000)


def test_perp_im():
    assert C.perp_im(-50_000) == pytest.approx(5_000)


# ---------------------------------------------------------------- contract rules
def test_contract_sizes_floor():
    assert C.contracts(2.57, "BTC") == pytest.approx(2.5)
    assert C.contracts(0.09, "BTC") == 0.0
    assert C.contracts(83.9, "ETH") == pytest.approx(83.0)


def test_tick_rounding_direction():
    S = 100_000.0
    # 0.0123 coin -> tick 0.0005: sell down to 0.0120, buy up to 0.0125
    assert C.round_px(0.0123 * S, S, "sell") == pytest.approx(0.0120 * S)
    assert C.round_px(0.0123 * S, S, "buy") == pytest.approx(0.0125 * S)
    # below 0.005 coin the tick is 0.0001
    assert C.round_px(0.00234 * S, S, "sell") == pytest.approx(0.0023 * S)
    assert C.round_px(0.0, S, "buy") == pytest.approx(0.0001 * S)


def test_strike_grid():
    assert C.listed_strike("BTC", 61_740, 61_740) == 62_000
    assert C.listed_strike("BTC", 7_260, 7_260) == 7_250
    assert C.listed_strike("ETH", 3_012, 3_012) == 3_000
    assert C.listed_strike("ETH", 1_530, 1_530) == 1_525


# ---------------------------------------------------------------- pricing / smile
def test_b76_parity_and_delta_strike():
    F_, K, s, T = 100.0, 105.0, 0.6, 30 / 365
    c, p = C.b76(F_, K, s, T, "C"), C.b76(F_, K, s, T, "P")
    assert c - p == pytest.approx(F_ - K)
    Kc = C.strike_from_delta(F_, s, T, 0.25, "C")
    assert C.b76_delta(F_, Kc, s, T, "C") == pytest.approx(0.25, abs=1e-6)
    Kp = C.strike_from_delta(F_, s, T, -0.25, "P")
    assert C.b76_delta(F_, Kp, s, T, "P") == pytest.approx(-0.25, abs=1e-6)


def test_smile_reproduces_fit_points():
    F_ = 100.0
    p25, atm, c25 = C.smile_points(FIT, 7)
    assert atm == pytest.approx(0.50)
    assert c25 - p25 == pytest.approx(-0.04)
    assert C.smile_iv(FIT, F_, F_, 7) == pytest.approx(0.50, abs=1e-9)
    Kc = C.strike_from_delta(F_, c25, 7 / 365, 0.25, "C")
    assert C.smile_iv(FIT, F_, Kc, 7) == pytest.approx(c25, abs=1e-9)
    # flat beyond the 25d strikes
    assert C.smile_iv(FIT, F_, 3 * F_, 7) == pytest.approx(c25, abs=1e-9)


def test_smile_total_variance_interpolation():
    _, a, _ = C.smile_points(FIT, 18.5)
    tv = 0.5 * 0.50 ** 2 * 7 + 0.5 * 0.55 ** 2 * 30
    assert a == pytest.approx(math.sqrt(tv / 18.5))
    assert C.smile_points(FIT, 3)[1] == pytest.approx(0.50)      # flat vol below 7 d


def test_half_model_clamped_to_fit_domain():
    deep = C.half_from_model(BETA, 6_000.0, 23_000.0, 17_000.0, 6.0, 0.7)
    edge = C.half_from_model(BETA, 6_000.0, 23_000.0, 23_000.0 * math.exp(-0.10), 6.0, 0.7)
    assert deep == pytest.approx(edge)
    assert deep < 6_000.0
    assert C.half_from_model(BETA, 3_000.0, 100_000.0, 100_000.0, 45.0, 0.5) == pytest.approx(
        C.half_from_model(BETA, 3_000.0, 100_000.0, 100_000.0, 30.0, 0.5))


# ---------------------------------------------------------------- hedge / stats
def test_hedge_flat_path_costs_only():
    S = np.full(169, 100.0)
    legs = [{"K": 100.0, "iv": 0.5, "cp": "C", "q": -10.0}, {"K": 100.0, "iv": 0.5, "cp": "P", "q": -10.0}]
    h = C.hedge_legs(S, legs, 7, 24, "ETH")
    assert h["cum_pnl"][-1] == pytest.approx(0.0)
    assert h["cum_cost"][-1] >= 0.0
    # short straddle at the money: delta ~ -(q)(2N(d1)-1) small and positive hedge ~ +q x (2N(d1) - 1)
    assert abs(h["pos"][0]) < 1.0


def test_funding_paid_sign():
    pos = np.full(24, 2.0)
    S = np.full(25, 100.0)
    t0 = 0
    cum = C.funding_cum(pos, S, t0, np.array([8 * C.H_MS]), np.array([0.001]))
    assert cum[-1] == pytest.approx(2.0 * 100.0 * 0.001)      # long hedge pays a positive rate


def test_max_drawdown_and_cvar():
    eq = np.array([1.0, 3.0, 0.0, 2.0, 4.0])
    mdd, peak, rec = C.max_drawdown(eq)
    assert mdd == pytest.approx(-3.0) and peak == 1 and rec == 2
    assert C.cvar(np.array([-5.0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), 0.9) == pytest.approx(-5.0)


# ---------------------------------------------------------------- forward paper logic
def test_forward_pick_and_size():
    exp = int(datetime(2026, 12, 25, 8, tzinfo=UTC).timestamp() * 1000)
    ins = [{"expiration_timestamp": exp, "strike": k, "option_type": t, "instrument_name": f"BTC-{k}-{t}"}
           for k in (60_000.0, 62_000.0) for t in ("call", "put")] + [{"expiration_timestamp": exp, "strike": 61_000.0, "option_type": "call",
                                                                     "instrument_name": "BTC-61000-call"}]
    assert F.pick_straddle(ins, 61_200.0, exp) == ("BTC-62000.0-call", "BTC-62000.0-put", 62_000.0)
    assert F.size("BTC", 61_200.0) == pytest.approx(4.0)
    assert F.in_window(datetime(2026, 12, 25, 8, 10, tzinfo=UTC)) and not F.in_window(datetime(2026, 12, 25, 9, 0, tzinfo=UTC))


def test_forward_settle_accounting():
    legs = {"C": {"K": 100.0, "iv": 0.5, "bid": 3.0, "fee": 0.03, "real_cost": 0.2, "model_cost": 0.15},
            "P": {"K": 100.0, "iv": 0.5, "bid": 3.0, "fee": 0.03, "real_cost": 0.2, "model_cost": 0.15}}
    pos = {"q": 10.0, "legs": legs, "hedge": 0.0, "hedge_px": 100.0, "hedge_pnl": 0.0, "hedge_cost": 0.0, "funding_paid": 0.0}
    r = F.settle(pos, 100.0)
    assert r["net_usd"] == pytest.approx(10 * (6.0 - 0.06))
    r = F.settle(pos, 110.0)
    assert r["payoff_usd"] == pytest.approx(100.0)
    assert r["deliv_usd"] == pytest.approx(10 * min(0.00015 * 110, 0.125 * 10))
