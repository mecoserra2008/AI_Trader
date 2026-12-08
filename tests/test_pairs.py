"""PAIRS: LETF implied-index arithmetic, session flags, the two-leg book, convergence slope, data whitelist."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.pairs import book as K
from ai_trader.research.pairs import data as D
from ai_trader.research.pairs import spread as S
from ai_trader.research.pairs import study as T
from ai_trader.research.pairs import universe as U


def _idx(days: int = 3) -> pd.DatetimeIndex:
    return pd.date_range("2026-11-30 00:00", periods=days * 288, freq="5min", tz="UTC")


def test_session_flags_close_and_preopen():
    idx = _idx(2)
    f = S.session_flags(idx, 5)
    et = idx.tz_convert(S.NY)
    closes = et[f.is_close.to_numpy()]
    assert all((t.hour, t.minute) == (15, 55) for t in closes)
    pre = et[f.is_preopen.to_numpy()]
    assert all((t.hour, t.minute) == (9, 25) for t in pre)
    assert f.in_session.sum() == 2 * 78     # Mon 11-30 and Tue 12-01: 78 five-minute bars each


def test_early_close_and_holiday():
    idx = pd.date_range("2026-11-26 00:00", periods=2 * 288, freq="5min", tz="UTC")   # Thanksgiving + early close
    f = S.session_flags(idx, 5)
    assert not f[f.day == pd.Timestamp("2026-11-26").date()].in_session.any()
    c = idx.tz_convert(S.NY)[f.is_close.to_numpy()]
    assert len(c) == 1 and (c[0].hour, c[0].minute) == (12, 55)


def test_letf_implied_index_exact_arithmetic_gives_zero_spread():
    """Cash-exact daily-reset funds (bull +3, bear -3 and 1x) produce a zero implied-index spread at every bar."""
    idx = _idx(3)
    f = S.session_flags(idx, 5)
    rng = np.random.default_rng(1)
    ix = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))
    bull, bear = np.empty(len(idx)), np.empty(len(idx))
    rb, rs, ri = 50.0, 40.0, ix[0]
    for i in range(len(idx)):
        r = ix[i] / ri - 1
        bull[i], bear[i] = rb * (1 + 3 * r), rs * (1 - 3 * r)
        if f.is_close.iloc[i]:
            rb, rs, ri = bull[i], bear[i], ix[i]
    ic = f.is_close.to_numpy()
    a = S.implied_log_index(bull, ic, 3)
    b = S.implied_log_index(bear, ic, -3)
    c = S.implied_log_index(ix, ic, 1)
    assert np.nanmax(np.abs(a - b)) < 1e-10
    assert np.nanmax(np.abs((a - a[0]) - (np.log(ix) - np.log(ix[0])))) < 1e-10
    assert np.nanmax(np.abs(c - (np.log(ix) - np.log(ix[0])))) < 1e-12
    # the raw log ratio of the two funds is NOT constant (volatility decay), the implied one is
    assert np.std(np.log(bull) + np.log(bear)) > 1e-4


def test_pair_hedges():
    assert U.BY_ID["SOXL_SOXS"].hedge == 1.0        # long both legs
    assert U.BY_ID["TQQQ_QQQ"].hedge == -3.0        # $1 TQQQ vs $3 QQQ short
    assert U.BY_ID["XAUT_PAXG"].hedge == -1.0


def _panel(a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01", periods=len(a), freq="5min", tz="UTC")
    p = pd.DataFrame({"a_o": a, "b_o": b, "a_c": a, "b_c": b, "fund_a": 0.0, "fund_b": 0.0}, index=idx)
    p["s"] = np.log(a) - np.log(b)
    return p


def test_book_profits_from_reversion_and_charges_costs():
    n = 400
    a = np.full(n, 100.0)
    b = np.full(n, 100.0)
    a[200:203] = 101.0        # a 100 bp dislocation that reverts after 3 bars
    p = _panel(a, b)
    z = np.full(n, 0.5)
    z[200:203] = 3.0          # signal at the close of bar 200 -> short the spread at the open of 201 (price 101)
    z[203] = -0.1             # reverted at the close of 203 -> exit at the open of 204 (price 100)
    tr, pnl = K.run(p, -1.0, K.BookSpec(L=50, z_in=2.0, c_a=5.0, c_b=5.0), z=z)
    assert len(tr) == 1
    t = tr.iloc[0]
    assert t.side == -1 and t.reason == "revert"
    assert t.gross_bp == pytest.approx(-(100 - 101) / 101 * 1e4, rel=1e-6)
    assert t.cost_bp == pytest.approx(5 + 5 + 5 * 100 / 101 + 5, rel=1e-6)
    assert pnl.sum() == pytest.approx(t.net_bp, rel=1e-9)


def test_book_funding_sign():
    n = 50
    p = _panel(np.full(n, 100.0), np.full(n, 100.0))
    p.loc[p.index[10], "fund_a"] = 0.001     # +10 bp on A while long A -> pays 10 bp
    z = np.full(n, -1.0)
    z[5] = -2.5
    z[20] = 0.1
    tr, _ = K.run(p, -1.0, K.BookSpec(L=10, z_in=2.0, c_a=0.0, c_b=0.0), z=z)
    assert tr.iloc[0].side == 1
    assert tr.iloc[0].funding_bp == pytest.approx(-10.0)


def test_pooled_slope_detects_convergence():
    rng = np.random.default_rng(3)
    days = [f"2026-12-{d:02d}" for d in range(1, 29)]
    rows = []
    for d in days:
        for _ in range(5):
            x = rng.normal(0, 20)
            rows.append({"day": d, "d": x, "y": -0.8 * x + rng.normal(0, 5)})
    r = T.pooled_slope(pd.DataFrame(rows))
    assert r["slope"] == pytest.approx(-0.8, abs=0.1)
    assert r["p_one_sided_lt0"] < 1e-6


def test_whitelist_blocks_spy_and_unknown():
    with pytest.raises(RuntimeError):
        D._get("/v5/market/kline", {"symbol": "SPYUSDT"})
    with pytest.raises(RuntimeError):
        D._get("/v5/market/kline", {"symbol": "DOGEUSDT"})
    with pytest.raises(RuntimeError):
        D._get("/v5/order/create", {"symbol": "BTCUSDT"})
    assert "SPYUSDT" not in U.SYMBOLS and "SPY" not in U.SYMBOLS


def test_book_delay_shifts_fills():
    n = 400
    a = np.full(n, 100.0)
    a[200:204] = 101.0
    p = _panel(a, np.full(n, 100.0))
    z = np.full(n, 0.5)
    z[200:203] = 3.0
    z[203] = -0.1
    tr, pnl = K.run(p, -1.0, K.BookSpec(L=50, z_in=2.0, c_a=0.0, c_b=0.0), z=z, delay=1)
    t = tr.iloc[0]
    assert t.entry_ts == p.index[202] and t.exit_ts == p.index[205]
    assert t.gross_bp == pytest.approx(-(100 - 101) / 101 * 1e4, rel=1e-6)
    assert pnl.sum() == pytest.approx(t.net_bp, rel=1e-9)
