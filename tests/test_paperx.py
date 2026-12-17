"""PAPERX: classifier arithmetic, calendar flags, point-in-time joins and BAB construction (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research import paperx_classifier as K
from ai_trader.research import paperx_data as D
from ai_trader.research import paperx_study as S


def test_forbidden_ticker_guard():
    with pytest.raises(RuntimeError):
        D.guard(["QQQ", "SPY"])
    assert "SPY" not in D.U14 and "SPYUSDT" not in D.U14.values()


def test_checklist_signs_and_range():
    assert K.checklist(K.parse("111101110")[None, :])[0] == 7
    assert K.checklist(K.parse("000010001")[None, :])[0] == -2
    assert len(K.FKEYS) == 9 and all(len(c[5]) == 9 and len(c[6]) == 9 for c in K.CALIB)


def test_auc_and_kappa():
    y = np.array([0, 0, 1, 1])
    assert K.auc(np.array([0, 1, 2, 3.0]), y) == 1.0
    assert K.auc(np.array([1, 1, 1, 1.0]), y) == 0.5
    x = np.array([1, 0, 1, 0.0])
    assert K.kappa(x, x) == pytest.approx(1.0)


def test_calibration_counts():
    cal = K.calibrate()
    assert cal["n"] == len(K.CALIB) == 43
    assert 0 < cal["base_rate"] < 1
    assert 0.5 <= cal["blind"]["checklist_auc"] <= 1.0


def test_tom_flags():
    cal = pd.bdate_range("2024-01-01", "2024-03-29")
    f = S.tom_flags(cal)
    assert f.loc["2024-01-31", "tom"] == 1 and f.loc["2024-01-31", "off"] == -1
    assert f.loc["2024-02-01", "tom"] == 1 and f.loc["2024-02-05", "tom"] == 1  # 3rd trading day of Feb
    assert f.loc["2024-02-06", "tom"] == 0 and f.loc["2024-01-30", "tom"] == 0
    assert f.tom.groupby(cal.to_period("M")).sum().max() <= 4


def test_tom_strategy_costs_two_legs_per_window():
    cal = pd.bdate_range("2024-01-01", "2024-03-29")
    f = S.tom_flags(cal)
    x = pd.Series(0.0, index=cal)
    p = S.tom_strategy(x, f, 5.0)
    # zero returns: P&L is only costs. Complete windows Jan 31-Feb 5 and Feb 29-Mar 5 cost 2 legs each; the window cut
    # by the sample start (Jan 1-3) pays only its exit and the one cut by the end (Mar 29) only its entry: 6 legs
    assert p.sum() == pytest.approx(-6 * 5e-4)
    assert (p != 0).sum() == 6


def test_known_ts_crypto_is_next_day():
    d = pd.DatetimeIndex(["2024-03-04"])
    assert S.known_at_us_close("BTC-USD", d)[0] == pd.Timestamp("2024-03-05")
    assert S.known_at_us_close("EURUSD=X", d)[0] == pd.Timestamp("2024-03-05")
    assert S.known_at_us_close("QQQ", d)[0] == pd.Timestamp("2024-03-04 21:00")  # 16:00 New York (EST) in UTC


def test_us_close_panel_never_uses_a_later_close(tmp_path, monkeypatch):
    cal = pd.bdate_range("2024-03-04", "2024-03-08")
    crypto = pd.Series(np.arange(10, 17, dtype=float), index=pd.date_range("2024-03-03", periods=7, freq="D"))
    qqq = pd.Series(np.arange(100, 105, dtype=float), index=cal)
    monkeypatch.setattr(D, "load_closes", lambda tickers: pd.DataFrame({"BTC-USD": crypto, "QQQ": qqq})[list(tickers)])
    P = S.us_close_panel(["BTC-USD", "QQQ"], cal)
    # at the US close of 03-04 only the crypto close of 03-03 (known 03-04 00:00 UTC) is usable
    assert P.loc["2024-03-04", "BTC-USD"] == crypto.loc["2024-03-03"]
    assert P.loc["2024-03-08", "BTC-USD"] == crypto.loc["2024-03-07"]
    assert (P["QQQ"] == qqq).all()


def test_ts_signal_needs_a_year_and_is_bounded():
    idx = pd.bdate_range("2020-01-01", periods=400)
    x = pd.DataFrame({"a": np.full(400, 0.001), "b": np.full(400, -0.001)}, index=idx)
    s = S.ts_signal(x)
    assert s.iloc[:251].isna().all().all()
    assert s["a"].iloc[-1] == 1.0 and s["b"].iloc[-1] == -1.0


def test_bab_weights_are_beta_neutral_ex_ante():
    B = pd.DataFrame([[0.5, 0.8, 1.0, 1.2, 1.4, 1.9]], columns=list("abcdef"), index=[pd.Timestamp("2024-01-07")])
    for fp in (True, False):
        W = S.bab_weights(B, B.index, fp)
        assert float((W.iloc[0] * B.iloc[0]).sum()) == pytest.approx(0.0, abs=1e-12)
        assert W.iloc[0]["a"] > 0 and W.iloc[0]["f"] < 0


def test_betas_use_only_past_data():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", periods=500, freq="D")
    r = pd.DataFrame(rng.normal(0, 0.02, (500, 4)), index=idx, columns=list("abcd"))
    b1 = S.betas(r)
    r2 = r.copy()
    r2.iloc[450:] *= 5  # changing the future must not change earlier betas
    b2 = S.betas(r2)
    pd.testing.assert_frame_equal(b1.iloc[:450], b2.iloc[:450])
    assert b1.iloc[:364].isna().all().all()
