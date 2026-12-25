"""OPTW2 offline unit tests (no data files, no network)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from ai_trader.research import opx_surface as X
from ai_trader.research.optw2 import books as BK
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import heston as HS
from ai_trader.research.optw2 import stats as ST
from ai_trader.research.optw2 import surface as SF


def test_heston_black_limit():
    F = np.full(5, 100.0)
    K = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    cp = np.where(K >= 100, 1.0, -1.0)
    tau = 7 / 365
    p = np.array([0.36, 1.0, 0.36, 0.0501, 0.0])
    m = HS.prices(F, K, tau, cp, p, 0.6 * np.sqrt(tau))
    iv = X.implied_vol(m, F, K, tau, cp)
    assert np.all(np.abs(iv - 0.6) < 0.002)


def test_bates_martingale_and_parity():
    p = np.array([0.3, 2.0, 0.4, 1.5, -0.3, 3.0, -0.05, 0.1])
    assert abs(HS.cf(np.array([-1j]), 0.1, p)[0] - 1) < 1e-10
    F, K = np.array([100.0]), np.array([105.0])
    c = HS.prices(F, K, 0.05, np.array([1.0]), p, 0.12)
    put = HS.prices(F, K, 0.05, np.array([-1.0]), p, 0.12)
    assert abs((c - put)[0] - (F - K)[0]) < 1e-9


def test_parity_basis_recovers_forward():
    S, b, tau = 100.0, 0.004, 30 / 365
    F = S * np.exp(b)
    rows = []
    for K in (95.0, 100.0, 105.0):
        for cp in (1.0, -1.0):
            px = float(X.b76_price(F, K, tau, 0.6, cp)) / F                   # Deribit inverse: coin price = USD / F
            rows.append({"strike": K, "cp": "C" if cp > 0 else "P", "last_mark": px, "last_index": S})
    assert abs(SF.parity_basis(pl.DataFrame(rows)) - b) < 1e-9


def test_verdict_rule():
    good = {"IS": {"mean": 0.1, "p": 0.01, "p_neg": 0.99}, "HO": {"mean": 0.2, "p": 0.02}}
    assert ST.verdict(good)["verdict"] == "supports"
    t3 = {"IS": {"mean": 0.1, "p": 0.10, "p_neg": 0.9}, "HO": {"mean": 0.01, "p": 0.4}}
    v = ST.verdict(t3)
    assert v["verdict"] == "inconclusive" and v["tier_3a"]
    assert not ST.verdict(t3, placebo_ok=False)["tier_3a"]
    bad = {"IS": {"mean": -0.1, "p": 0.99, "p_neg": 0.01}, "HO": {"mean": -0.1, "p": 0.9}}
    assert ST.verdict(bad)["verdict"] == "contradicts"


def test_vol_scale_is_point_in_time():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 300)
    z1 = ST.vol_scale(r)
    r2 = r.copy()
    r2[200:] *= 50.0                                   # a future shock must not change earlier scaled values
    z2 = ST.vol_scale(r2)
    assert np.allclose(z1[:200], z2[:200])


def test_hedge_arrays_no_delta_no_trades():
    S = np.full(30, 100.0)
    h = BK.hedge_arrays(S, np.zeros(28), np.zeros(28), 0.5, 1.0, "BTC", "BAND10", "TAKER", None, None)
    assert h["n_trades"] == 0 and h["cost"].sum() == 0 and h["pnl"].sum() == 0


def test_hedge_arrays_taker_cost():
    S = np.linspace(100, 101, 30)
    dl = np.full(28, -1.0)                              # constant delta -1 -> hedge +1 once, unwind once
    h = BK.hedge_arrays(S, dl, np.zeros(28), 0.5, 1.0, "BTC", "D24", "TAKER", None, None)
    assert h["n_trades"] >= 1
    assert abs(h["pnl"].sum() - (S[28] - S[0])) < 1e-9


def test_day_window_boundary():
    t = BK.ms_of(date(2025, 1, 10), 8)
    assert BK.day_of(t) == date(2025, 1, 10)
    assert BK.day_of(t - 1) == date(2025, 1, 9)


def test_cost_design_hours():
    X_ = CO.design(np.array([0.0, 0.1]), np.array([7.0, 30.0]), np.array([0.5, 0.6]), np.array([8, 12]))
    assert X_.shape == (2, 9)
    assert X_[0, 4:].sum() == 0 and X_[1, CO.COLS.index("h12")] == 1


def test_sign_placebo_detects_skill():
    rng = np.random.default_rng(1)
    g = rng.normal(0, 1, 400)
    s = np.sign(g)                                      # perfect foresight -> p ~ 0
    assert ST.sign_placebo(g, np.zeros(400), s, reps=200)["p"] < 0.01
