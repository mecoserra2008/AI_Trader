import math

import numpy as np
import pandas as pd

from ai_trader.research.blend import core as B


def test_metrics_basic():
    idx = pd.date_range("2026-01-01", periods=365, freq="D")
    g = pd.Series(np.full(365, math.log(1.10) / 365), index=idx)
    m = B.metrics(g)
    assert abs(m["cagr"] - 0.10) < 1e-9
    assert m["maxdd"] == 0.0 and m["n"] == 365 and not m["short"]
    g2 = pd.Series([0.0, math.log(0.9), math.log(1 / 0.9 * 0.95), 0.0], index=idx[:4])
    m2 = B.metrics(g2)
    assert abs(m2["maxdd"] - 0.10) < 1e-12 and m2["short"] and m2["dd_days"] == 3
    assert abs(m2["worst"] + 0.10) < 1e-12 and abs(m2["in_mkt"] - 0.5) < 1e-12


def test_trading_clock_sums_weekend_onto_monday():
    idx = pd.date_range("2026-12-04", "2026-12-08", freq="D")  # Fri..Tue
    g = pd.DataFrame({"x": [0.01, 0.02, 0.03, 0.04, 0.05]}, index=idx)
    td = pd.DatetimeIndex(["2026-12-04", "2026-12-07", "2026-12-08"])
    t = B.to_trading_clock(g, td)
    assert list(t.index) == list(td)
    assert np.allclose(t.x.to_numpy(), [0.01, 0.02 + 0.03 + 0.04, 0.05])


def test_erc_equal_contributions_with_negative_correlation():
    S = np.array([[0.04, -0.01, 0.002], [-0.01, 0.01, 0.0], [0.002, 0.0, 0.0004]])
    w = B.w_erc(S)
    rc = w * (S @ w)
    assert (w > 0).all() and abs(w.sum() - 1) < 1e-12
    assert np.allclose(rc / rc.sum(), 1 / 3, atol=1e-6)


def test_mv_long_only():
    S = np.diag([0.04, 0.01, 0.09])
    w = B.w_mv(S)
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-9
    iv = 1 / np.diag(S)
    assert np.allclose(w, iv / iv.sum(), atol=1e-4)


def test_backtest_is_past_only_and_drifts():
    idx = pd.date_range("2026-01-01", "2026-04-30", freq="D")
    rng = np.random.default_rng(0)
    R = pd.DataFrame({"a": rng.normal(0, 0.01, len(idx)), "b": rng.normal(0, 0.02, len(idx))}, index=idx)
    rf = pd.Series(0.0, index=idx)
    base = B.backtest(R, rf, "ERC", {"a": 0, "b": 0}, start="2026-03-01")
    # a shock AFTER a rebalance date cannot change that rebalance's weights
    R2 = R.copy()
    R2.loc["2026-04-15", "b"] = 0.5
    alt = B.backtest(R2, rf, "ERC", {"a": 0, "b": 0}, start="2026-03-01")
    assert base["weights"]["2026-03-01"] == alt["weights"]["2026-03-01"]
    assert base["weights"]["2026-04-01"] == alt["weights"]["2026-04-01"]
    assert (base["r"].loc[:"2026-04-14"] == alt["r"].loc[:"2026-04-14"]).all()
    # fixed 100 % in one sleeve, zero cost: portfolio = that sleeve
    one = B.backtest(R, rf, None, {"a": 0}, fixed={"a": 1.0, "b": 0.0}, start="2026-03-01")
    assert np.allclose(one["r"].to_numpy(), R.loc["2026-03-01":, "a"].to_numpy())


def test_backtest_costs_on_first_allocation():
    idx = pd.date_range("2026-01-01", "2026-03-10", freq="D")
    R = pd.DataFrame({"a": np.zeros(len(idx))}, index=idx)
    bt = B.backtest(R.assign(a=1e-3 * (np.arange(len(idx)) % 2)), pd.Series(0.0, index=idx), None, {"a": 5.5},
                    fixed={"a": 1.0}, start="2026-03-01")
    assert abs(bt["cost"] - 5.5e-4) < 1e-12


def test_paired_sharpe_identical_is_zero():
    rng = np.random.default_rng(1)
    x = rng.normal(0.001, 0.01, 300)
    t = B.paired_sharpe_test(x, x, np.zeros(300), B=200)
    assert t["diff"] == 0.0 and t["p"] > 0.9
