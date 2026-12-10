"""SPREADSC: past-only weights, the walk-forward backtest, caps and the weight schemes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.spreadsc import core as C


def _panel(n: int = 400, k: int = 4, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    X = rng.normal(0.0003, [0.003, 0.006, 0.01, 0.02][:k], size=(n, k))
    R = pd.DataFrame(X, index=idx, columns=[f"s{i}" for i in range(k)])
    R.iloc[:150, 3] = np.nan  # a late sleeve
    return R


def test_cap_project_respects_cap_and_sum():
    w = C.cap_project(np.array([10.0, 1.0, 1.0, 1.0]), 0.4)
    assert w.max() <= 0.4 + 1e-12 and abs(w.sum() - 1) < 1e-12
    w2 = C.cap_project(np.array([1.0, 3.0]), 0.4)  # infeasible: both at the cap, 20 % cash
    assert np.allclose(w2, [0.4, 0.4])


@pytest.mark.parametrize("scheme", list(C.SCHEMES))
def test_schemes_long_only_capped(scheme):
    rng = np.random.default_rng(3)
    A = rng.normal(size=(200, 5)) @ np.diag([0.5, 1, 2, 3, 4]) + rng.normal(size=(200, 1))
    S = np.cov(A.T)
    w = C.SCHEMES[scheme](S, 0.4)
    assert (w >= -1e-12).all() and w.max() <= 0.4 + 1e-9 and abs(w.sum() - 1) < 1e-6


def test_mdr_and_hrp_equal_on_iid_equal_vol():
    S = np.eye(4) * 0.01
    assert np.allclose(C.w_mdr(S, 1.0), 0.25, atol=1e-4)
    assert np.allclose(C.hrp_raw(S), 0.25)
    assert abs(C.div_ratio(np.full(4, 0.25), S) - 2.0) < 1e-9  # DR^2 = 4 independent bets


def test_hrp_downweights_a_correlated_cluster():
    # two nearly identical sleeves + one independent, equal vols: HRP gives the independent one ~half
    S = np.array([[1, 0.95, 0], [0.95, 1, 0], [0, 0, 1.0]]) * 1e-4
    w = C.hrp_raw(S)
    assert w[2] > 0.45 and abs(w[0] - w[1]) < 1e-9


def test_enb():
    assert abs(C.enb(np.eye(5))["pr"] - 5) < 1e-9
    one = C.enb(np.ones((3, 3)))
    assert abs(one["pr"] - 1) < 1e-9 and abs(one["entropy"] - 1) < 1e-9


def test_target_weights_use_only_past_and_eligibility():
    R = _panel()
    t = 200
    _w, info = C.target_weights(R.iloc[:t], "ERC")
    assert set(info["eligible"]) == {"s0", "s1", "s2", "s3"}  # s3 has 50 past days >= 30
    w_short, info_s = C.target_weights(R.iloc[:170], "ERC")
    assert "s3" not in info_s["eligible"] and w_short["s3"] == 0.0  # only 20 past days


@pytest.mark.parametrize("scheme", ["EW", "IV", "ERC", "HRP", "MV", "MDR"])
def test_backtest_is_past_only(scheme):
    """Changing returns from day t on must not change any weight set before t, nor any portfolio return before t."""
    R = _panel()
    rf = pd.Series(0.0001, index=R.index)
    cost = {c: 5.5 for c in R.columns}
    a = C.backtest(R, rf, scheme, cost, start="2025-03-01", vt=0.10)
    R2 = R.copy()
    cut = pd.Timestamp("2025-09-10")
    R2.loc[cut:] = R2.loc[cut:] * -7.0 + 0.01  # a wildly different future
    b = C.backtest(R2, rf, scheme, cost, start="2025-03-01", vt=0.10)
    before = a["r"].index < cut
    assert np.allclose(a["r"][before], b["r"][before])
    assert np.allclose(a["W"][before], b["W"][before])
    # the first rebalance after the change (2025-10-01) does differ: the test has power
    assert not np.allclose(a["W"].loc["2025-10-01"], b["W"].loc["2025-10-01"])


def test_backtest_rebalances_monthly_and_drifts():
    R = _panel()
    rf = pd.Series(0.0, index=R.index)
    bt = C.backtest(R, rf, "EW", {c: 0.0 for c in R.columns}, start="2025-03-01")
    W = bt["W"]
    assert set(bt["diag"]) == {d for d in map(str, W.index.date) if d.endswith("-01")}
    # within a month the weights drift (not constant) but the sum stays ~1 with zero rf and no cash
    jun = W.loc["2025-06-01":"2025-06-30"]
    assert jun.diff().abs().sum().sum() > 0
    assert (W.loc["2025-06-01"].max() <= 0.4 + 1e-12)


def test_vol_target_gross_cap():
    R = _panel()
    rf = pd.Series(0.0, index=R.index)
    bt = C.backtest(R[["s0"]], rf, "EW", {"s0": 0.0}, start="2025-03-01", vt=0.50, gross_cap=2.0, cap=1.0)
    assert bt["W"]["s0"].max() <= 2.0 * 1.05  # drift can move it slightly above between rebalances
    assert abs(bt["W"]["s0"].loc["2025-04-01"] - 2.0) < 1e-9  # 0.3 % daily vol -> needs > 2x: capped at 2
