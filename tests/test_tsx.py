"""Tests for the TSX (SPCX vs TSLA) research code: causal statistics, the pair book and the merger model."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.tsx import book as B
from ai_trader.research.tsx import merger as M
from ai_trader.research.tsx import spread as S


def _panel(s: np.ndarray, t: np.ndarray, sess: bool = True) -> pd.DataFrame:
    idx = pd.date_range("2026-11-02 14:30", periods=len(s), freq="5min", tz="UTC")
    p = pd.DataFrame({"s_o": s, "t_o": t, "s_c": s, "t_c": t, "fund_s": 0.0, "fund_t": 0.0, "session": sess}, index=idx)
    p["lnls"], p["lnlt"] = np.log(p.s_c), np.log(p.t_c)
    p["spread"] = p.lnls - p.lnlt
    return p


def test_zscore_is_causal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500).cumsum()
    z1 = B.zscore(x, 50)
    x2 = x.copy()
    x2[300:] += 100.0          # a future change must not alter earlier z values
    z2 = B.zscore(x2, 50)
    assert np.allclose(z1[:300], z2[:300], equal_nan=True)


def test_kalman_recovers_beta_and_is_causal():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 0.01, 3000)) + 5
    y = 0.3 + 1.5 * x + rng.normal(0, 0.002, 3000)
    k = S.kalman_beta(y, x, delta=1e-6, warm=200)
    assert abs(np.nanmedian(k.b[-500:]) - 1.5) < 0.05
    y2 = y.copy()
    y2[2000:] += 1.0
    k2 = S.kalman_beta(y2, x, delta=1e-6, warm=200)
    assert np.allclose(k.e[:2000], k2.e[:2000], equal_nan=True)


def test_ou_half_life():
    rng = np.random.default_rng(2)
    phi = 0.9
    s = np.zeros(20000)
    for i in range(1, len(s)):
        s[i] = phi * s[i - 1] + rng.normal()
    hl = S.ou_half_life(s)["half_life"]
    assert abs(hl - (-math.log(2) / math.log(phi))) < 0.6


def test_chow_detects_beta_break():
    rng = np.random.default_rng(3)
    x = rng.normal(size=2000)
    y = np.where(np.arange(2000) < 1000, 0.5 * x, 1.5 * x) + rng.normal(0, 0.5, 2000)
    X = np.column_stack([np.ones(2000), x])
    assert S.chow(y, X, 1000, hac_lag=5)["p"] < 1e-6
    y0 = 0.5 * x + rng.normal(0, 0.5, 2000)
    assert S.chow(y0, X, 1000)["p"] > 0.001


def test_cusum_alarm_on_drift_only():
    rng = np.random.default_rng(4)
    z = rng.normal(size=300)
    a0, _ = S.cusum_alarm(z, 0.5, 8.0)
    z2 = z.copy()
    z2[150:] += 2.0
    a1, _ = S.cusum_alarm(z2, 0.5, 8.0)
    assert a0[:150].sum() == a1[:150].sum()
    assert a1[150:170].any()


def test_book_round_trip_costs_and_gap_fill():
    # flat prices: a z signal opens and closes a trade; the net equals minus the costs
    n = 40
    s = np.full(n, 100.0)
    t = np.full(n, 200.0)
    p = _panel(s, t)
    z = np.zeros(n)
    z[5] = 2.5            # rich -> short the spread at the open of bar 6
    z[6:] = 1.0
    z[10] = -0.1          # revert -> exit at the open of bar 11
    spec = B.BookSpec(z_in=2.0, z_out=0.0, z_stop=5, max_hold=100, c_in=3.3, c_out=7.5)
    tr, pnl = B.run(p, z, spec)
    assert len(tr) == 1
    r = tr.iloc[0]
    assert r.entry_ts == p.index[6] and r.exit_ts == p.index[11] and r.side == -1
    assert r.gross_bp == pytest.approx(0.0)
    assert r.net_bp == pytest.approx(-(3.3 * 2 + 7.5 * 2))
    assert pnl.sum() == pytest.approx(r.net_bp)


def test_book_gap_taken_in_full():
    # the spread gaps 10 % against a short-spread position between bars: the exit fills after the gap, no stop-level fill
    n = 30
    s = np.full(n, 100.0)
    s[9:] = 110.0
    t = np.full(n, 100.0)
    p = _panel(s, t)
    z = np.zeros(n)
    z[3] = 2.2
    z[4:] = 2.0
    z[9] = 6.0            # stop triggers on bar 9's close -> exit at bar 10's open (110)
    tr, _ = B.run(p, z, B.BookSpec(z_in=2.0, z_stop=4.5, c_in=0, c_out=0))
    assert tr.iloc[0].reason == "stop"
    assert tr.iloc[0].gross_bp == pytest.approx(-1000.0)


def test_funding_sign():
    n = 20
    p = _panel(np.full(n, 100.0), np.full(n, 100.0))
    p.loc[p.index[8], "fund_s"] = 0.001   # long SPCX pays 10 bp
    z = np.zeros(n)
    z[2] = -2.5                            # cheap -> long the spread (long SPCX)
    z[3:] = -1.0
    z[15] = 0.1
    tr, _ = B.run(p, z, B.BookSpec(z_in=2.0, c_in=0, c_out=0))
    assert tr.iloc[0].side == 1
    assert tr.iloc[0].funding_bp == pytest.approx(-10.0)


def test_merger_model_identities():
    s_sa, pi = -1.0, 0.25
    assert M.expected_spread(s_sa, 0.0, pi) == s_sa
    assert M.expected_spread(s_sa, 1.0, pi) == pytest.approx(s_sa - math.log(1.25))
    # termination jump of p log(1+pi) implies p
    assert M.implied_p(0.4 * math.log(1.25), pi) == pytest.approx(0.4)


def test_session_mask_new_york_hours():
    idx = pd.DatetimeIndex(["2026-11-02 14:30", "2026-11-02 14:25", "2026-11-02 20:55", "2026-11-02 21:00",
                            "2026-10-30 13:30", "2026-11-01 15:00"], tz="UTC")
    m = S.session_mask(idx, 5)
    # EST after 11-01: 09:30 ET = 14:30 UTC; EDT before: 13:30 UTC; Sunday excluded
    assert m.tolist() == [True, False, True, False, True, False]


# ---------------------------------------------------------------------------------------------------- TSX2 (anchor angles)
def test_position_book_costs_and_flip():
    from ai_trader.research.tsx import anchor as A

    p = _panel(np.full(6, 100.0), np.full(6, 50.0))
    tg = np.array([1, 1, -1, -1, 0, 0], float)       # decided at closes 0..5, filled at the next open
    pnl, held = A.position_book(p, tg, c_in=3.3, c_out=7.5)
    assert list(held[1:5]) == [1, 1, -1, -1]
    assert pnl[1] == pytest.approx(-6.6)                # open both legs
    assert pnl[3] == pytest.approx(-15.0 - 6.6)         # flip: close both legs at taker, open both at maker
    assert pnl[5] == pytest.approx(0.0) and pnl[4] == pytest.approx(0.0)


def test_variance_ratio_random_walk_vs_reverting():
    from ai_trader.research.tsx import anchor as A

    rng = np.random.default_rng(3)
    x = rng.normal(size=4000)
    v = A.variance_ratio(x, 5)
    assert abs(v["vr"] - 1) < 0.1 and abs(v["z_robust"]) < 3
    y = np.diff(rng.normal(size=4001))                  # increments of white noise: strongly mean-reverting levels
    w = A.variance_ratio(y, 5)
    assert w["vr"] < 0.5 and w["z_robust"] < -5


def test_online_anchors_are_causal():
    from ai_trader.research.tsx import anchor as A

    rng = np.random.default_rng(4)
    idx = pd.date_range("2026-07-01 21:00", periods=80, freq="1D", tz="UTC")
    y = pd.Series(np.cumsum(rng.normal(0, 0.04, 80)) - 0.9, index=idx)
    y2 = y.copy()
    y2.iloc[60:] += 0.5                                  # a future change must not alter earlier anchors
    for f in (lambda s: A.bp_anchor_daily(s, min_n=30).anchor, lambda s: A.cusum_anchor_daily(s, 4.0).anchor):
        a1, a2 = f(y).to_numpy(), f(y2).to_numpy()
        assert np.allclose(a1[:60], a2[:60], equal_nan=True)


def test_rw_first_passage_has_zero_mean_gross():
    from ai_trader.research.tsx import anchor as A

    r = A.rw_first_passage(0.10, 0.04, 120, 21.6, n_sim=20000)
    assert r["p_return_sim"] == pytest.approx(r["p_return_reflection"], abs=0.06)
    assert abs(r["gross_mean_bp"]) < 80                  # optional stopping: no exit rule has an edge on a driftless walk
    assert r["mae_p05_bp"] < -4000


def test_forward2_bucket_books_weekend_to_next_close():
    from ai_trader.research.tsx import forward2 as F

    idx = pd.date_range("2026-12-11 19:00", "2026-12-14 21:00", freq="1h", tz="UTC")   # Fri 19:00 .. Mon 21:00
    closes = pd.DatetimeIndex([pd.Timestamp("2026-12-11 21:00", tz="UTC"), pd.Timestamp("2026-12-14 21:00", tz="UTC")])
    d = F.bucket_daily(np.ones(len(idx)), idx, closes)
    assert d.iloc[0] == 2                                # Fri 19:00 and 20:00 bars close by 21:00
    assert d.iloc[1] == len(idx) - 3                     # weekend and Monday bars go to Monday; the Mon 21:00 bar is pending
