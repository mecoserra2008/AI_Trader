"""SPREADMM fill model, accounting and quoting tests (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.spreadmm.engine import Engine, EngineCfg
from ai_trader.research.spreadmm.fills import Order, is_crossing, join_queue, maker_fill, round_px, taker_price
from ai_trader.research.spreadmm.strategies import ASCfg, ASQuote, Base, SigCfg

TICK = 0.01


def order(side=1, px=100.0, qty=1.0, queue=0.0):
    return Order(1, 0, side, px, qty, 0, queue)


# ------------------------------------------------------------------ fill model
def test_no_fill_without_trade_through_or_touch():
    o = order(1, 100.0)
    # prints never reach our bid: nothing, whatever the volume
    assert maker_fill(o, 100.01, 100.05, 1e6, 1e6, TICK) == (0.0, "")
    so = order(-1, 100.0)
    assert maker_fill(so, 99.90, 99.99, 1e6, 1e6, TICK) == (0.0, "")


def test_touch_with_queue_ahead_does_not_fill_until_queue_consumed():
    o = order(1, 100.0, qty=1.0, queue=500.0)
    # single-price candle at our bid with 300 of sells: queue 500 -> 200 left, no fill
    q, how = maker_fill(o, 100.0, 100.0, 0.0, 300.0, TICK)
    assert q == 0.0 and how == "" and o.queue_ahead == pytest.approx(200.0)
    # next candle: 250 of sells at our price -> 50 notional reaches us = 0.5 base units
    q, how = maker_fill(o, 100.0, 100.0, 0.0, 250.0, TICK)
    assert how == "queue" and q == pytest.approx(0.5)


def test_touch_multi_price_candle_uses_share():
    o = order(1, 100.0, qty=10.0, queue=0.0)
    q, _ = maker_fill(o, 100.0, 100.3, 0.0, 400.0, TICK, touch_share=0.5)
    assert q == pytest.approx(2.0)  # half of 400 notional at price 100


def test_trade_through_fills_in_full_at_limit():
    o = order(1, 100.0, qty=3.0, queue=1e9)  # even a huge queue: a print below our price means our level was cleared
    assert maker_fill(o, 99.98, 100.2, 0.0, 1.0, TICK) == (3.0, "through")
    so = order(-1, 100.0, qty=2.0, queue=1e9)
    assert maker_fill(so, 99.9, 100.02, 1.0, 0.0, TICK) == (2.0, "through")


def test_post_only_and_queue_join():
    assert is_crossing(1, 100.01, 100.0, 100.01, TICK)
    assert not is_crossing(1, 100.0, 100.0, 100.01, TICK)
    assert is_crossing(-1, 100.0, 100.0, 100.01, TICK)
    assert join_queue(1, 100.0, 100.0, 100.02, TICK, 5000.0) == 5000.0  # joins the back at the touch
    assert join_queue(1, 100.01, 100.0, 100.02, TICK, 5000.0) == 0.0  # improves the touch: first in line
    assert round_px(100.017, TICK, 1) == pytest.approx(100.01) and round_px(100.011, TICK, -1) == pytest.approx(100.02)


def test_taker_pays_touch_plus_impact():
    assert taker_price(1, 99.99, 100.01, 25.0) == pytest.approx(100.01)
    assert taker_price(-1, 99.99, 100.01, 25.0) == pytest.approx(99.99)
    assert taker_price(1, 99.99, 100.01, 1e5, sigma_1m_bp=5.0, v1m=1e5, depth_side=1e6) > 100.01


# ------------------------------------------------------------------ engine: adverse selection and accounting
def synth(mids_a, mids_b, lows_a=None, highs_a=None, spread=0.02, sells_a=None):
    n = len(mids_a)
    d = {"t": np.arange(n) * 3 + 1_800_000_000, "gap": np.zeros(n, bool)}
    for suf, mids, lows, highs, sells in (("_a", mids_a, lows_a, highs_a, sells_a), ("_b", mids_b, None, None, None)):
        m = np.asarray(mids, float)
        d["mid" + suf] = m
        d["lmid" + suf] = np.log(m)
        d["bid" + suf] = np.round(m - spread / 2, 2)
        d["ask" + suf] = np.round(m + spread / 2, 2)
        d["low" + suf] = np.asarray(lows, float) if lows is not None else m
        d["high" + suf] = np.asarray(highs, float) if highs is not None else m
        d["buy_notional" + suf] = np.zeros(n)
        d["sell_notional" + suf] = np.asarray(sells, float) if sells is not None else np.zeros(n)
        for c, v in (("l1_bid", 1000.0), ("l1_ask", 1000.0), ("sig1m_bp", 0.0), ("v1m", 0.0), ("depth_bid_25", 0.0), ("depth_ask_25", 0.0)):
            d[c + suf] = np.full(n, v)
    df = pd.DataFrame(d)
    spec = {"tick": TICK, "qty_step": 0.001, "min_qty": 0.001, "min_notional": 5.0, "maker_bps": 0.0, "taker_bps": 2.75,
            "funding_interval_min": 480, "symbol_type": "stock"}
    df.attrs.update(A="AUSDT", B="BUSDT", specs={"AUSDT": dict(spec), "BUSDT": dict(spec)})
    return df


class OneShot:
    """Places one maker buy on leg A at the bid at candle 0, then does nothing."""

    def attach(self, e):
        self.e = e

    def on_gap(self, i):
        pass

    def step(self, i):
        if i == 0:
            self.e.place(0, 1, self.e.bid[0][0], 0.25, "t")


def test_adverse_selection_is_measured_not_assumed():
    # A trades through our 99.99 bid in candle 1 and the mid keeps falling: the fill must show negative markouts
    n = 30
    mids = np.r_[100.0, 99.95, np.linspace(99.9, 99.5, n - 2)]
    lows = mids - 0.02
    df = synth(mids, np.full(n, 50.0), lows_a=lows, highs_a=mids + 0.02)
    e = Engine(df, None, EngineCfg()).run(OneShot())
    f = e.fills_frame()
    assert len(f) == 1 and f.iloc[0].how == "through" and f.iloc[0].i == 1
    assert f.iloc[0].px == pytest.approx(99.99)
    assert f.iloc[0]["mo_60s"] < 0 and f.iloc[0]["as_60s"] < 0  # the mid moved against the long fill
    # accounting identity: equity = edge + inventory, with fees 0 here; inventory = pos x (mid_end - ref_mid)
    eq_end = e.eq[-1]
    edge = (f.side * (f.ref_mid - f.px) * f.qty).sum()
    inv = 0.25 * (mids[-1] - f.iloc[0].ref_mid)
    assert eq_end == pytest.approx(edge + inv)
    assert e.fees == 0.0


def test_no_fill_when_market_only_touches_with_queue():
    n = 10
    mids = np.full(n, 100.0)
    df = synth(mids, np.full(n, 50.0), lows_a=np.full(n, 99.99), highs_a=np.full(n, 100.01), sells_a=np.full(n, 50.0))
    e = Engine(df, None, EngineCfg(queue_factor=1.0)).run(OneShot())
    # queue ahead 1000 notional, 25 per candle attributed (share 0.5 of 50) x 9 live candles = 225 < 1000: no fill
    assert len(e.fills) == 0


def test_cancel_latency_leaves_order_live_one_more_candle():
    class PlaceCancel(OneShot):
        def step(self, i):
            if i == 0:
                self.o = self.e.place(0, 1, self.e.bid[0][0], 0.25, "t")
            if i == 1:
                self.e.cancel(self.o)

    mids = np.array([100.0, 100.0, 99.9, 99.9, 99.9])
    lows = np.array([100.0, 100.0, 99.8, 99.8, 99.8])
    df = synth(mids, np.full(5, 50.0), lows_a=lows, highs_a=mids)
    e = Engine(df, None).run(PlaceCancel())
    assert len(e.fills) == 1 and e.fills[0].i == 2  # cancelled at the close of 1, still picked off in candle 2


# ------------------------------------------------------------------ quoting: inventory skew sign
def _asq(q_units: float):
    n = 5000
    rng = np.random.default_rng(0)
    ma = 100 * np.exp(np.cumsum(rng.normal(0, 2e-5, n)))
    mb = ma * 0.5
    df = synth(ma, mb)
    sig = {"s": np.log(ma) - np.log(mb), "mu": np.full(n, math.log(2.0)), "sd": np.full(n, 0.001),
           "z": np.zeros(n), "beta": np.ones(n), "var_c": np.full(n, 1e-8)}
    st = ASQuote(sig, SigCfg(H=100), 0, 25.0, asc=ASCfg(c_skew=0.5, kappa=1.3, q_max=5, guard=False))
    e = Engine(df, None)
    st.attach(e)
    e.i = n - 1
    e.pos[0] = q_units * 25.0 / ma[-1]
    e.pos[1] = -q_units * 25.0 / mb[-1]
    st.step(n - 1)
    bids = [o.px for o in e.orders if o.side > 0]
    asks = [o.px for o in e.orders if o.side < 0]
    return bids[0], asks[0]


def test_inventory_skew_sign():
    b0, a0 = _asq(0.0)
    bl, al = _asq(2.0)  # long the spread: both quotes move down (buy less eagerly, sell more eagerly)
    bs, as_ = _asq(-2.0)  # short: both move up
    assert bl < b0 and al < a0
    assert bs > b0 and as_ > a0


def test_band_state_machine_direction():
    n = 10
    sig = {"z": np.array([0, 2.5, 1.0, 0.1, -0.1, -2.6, -1, 0.2, 0, 0], float), "beta": np.ones(n)}
    b = Base(sig, SigCfg(H=100, z_in=2.0, z_out=0.0, z_stop=9.0), 1)
    states = []
    for i in range(n):
        ns = b.next_state(i)
        if ns != b.state and ns != 0:
            b.entry_i = i
        b.state = ns
        states.append(ns)
    assert states[1] == -1  # rich spread: sell it
    assert states[4] == 0  # exit when z crosses the mean
    assert states[5] == 1  # cheap spread: buy it


def test_beta_refresh_does_not_relevel_spread():
    from ai_trader.research.spreadmm.strategies import signal

    n = 6000
    rng = np.random.default_rng(1)
    lb = np.log(400.0) + np.cumsum(rng.normal(0, 1e-4, n))
    la = np.log(100.0) + lb - np.log(400.0) + rng.normal(0, 1e-5, n)
    df = synth(np.exp(la), np.exp(lb))
    s1 = signal(df, SigCfg(H=600, beta_every=0))["s"]
    # beta = 1 -> the cumulative hedged return equals the log ratio
    assert np.allclose(s1, la - lb)
    s2 = signal(df, SigCfg(H=600, beta_every=1200))
    # with refreshes the spread moves only by hedged returns: no jump bigger than a few return sd at refresh candles
    jumps = np.abs(np.diff(s2["s"]))
    assert jumps.max() < 1e-3
    # and the price mapping is consistent: s = log A - beta log B + off
    assert np.allclose(s2["s"], la - s2["beta"] * lb + s2["off"])


def test_queue_fills_are_lot_multiples():
    n = 6
    mids = np.full(n, 100.0)
    df = synth(mids, np.full(n, 50.0), lows_a=np.full(n, 99.99), highs_a=np.full(n, 99.99), sells_a=np.full(n, 25.0))
    for leg in ("AUSDT", "BUSDT"):
        df.attrs["specs"][leg]["qty_step"] = 0.1

    class Q(OneShot):
        def step(self, i):
            if i == 0:
                o = self.e.place(0, 1, self.e.bid[0][0], 1.0, "t")
                o.queue_ahead = 0.0  # first in line: 25 notional per candle = 0.25 units, rounded down to 0.2

    e = Engine(df, None).run(Q())
    assert all(abs(f.qty / 0.1 - round(f.qty / 0.1)) < 1e-9 for f in e.fills)
    assert e.fills and e.fills[0].qty == pytest.approx(0.2)


def test_equity_is_net_of_fees():
    class TakeOnce(OneShot):
        def step(self, i):
            if i == 0:
                self.e.take(0, 1, 1.0, "t")
            if i == 1:
                self.e.take(0, -1, 1.0, "t")

    n = 4
    df = synth(np.full(n, 100.0), np.full(n, 50.0))
    e = Engine(df, None).run(TakeOnce())
    # round trip at an unchanged mid: lose two half spreads (0.02) and two taker fees (2.75 bp of ~100 each)
    fees = 1.0 * (100.01 + 99.99) * 2.75e-4
    assert e.fees == pytest.approx(fees)
    assert e.eq[-1] == pytest.approx(-0.02 - fees)
