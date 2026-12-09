"""PAIRSTRESS pure pieces: bootstrap sanity, scenario P&L signs, past-only weights, HAC condition test, daily stop."""
import numpy as np
import pandas as pd

from ai_trader.research.pairstress import core as K


def test_bootstrap_constant_positive_has_no_drawdown():
    m = K.mc_summary(np.full(200, 0.001), n_paths=300, horizon=365, seed=0)
    assert m["p_loss_year"] == 0.0 and m["maxdd"]["p99"] == 0.0 and m["p_dd_gt_10pct"] == 0.0
    assert abs(m["ann_return"]["p50"] - (1.001**365 - 1)) < 1e-9


def test_bootstrap_zero_mean_loses_about_half_the_years():
    r = np.random.default_rng(1).normal(0, 0.01, 2000)
    r = r - r.mean()
    m = K.mc_summary(r, n_paths=2000, horizon=365, block=1.0, seed=2)
    assert 0.4 < m["p_loss_year"] < 0.75  # log drag pushes it a bit above 0.5
    assert m["maxdd"]["p50"] > 0.05 and m["underwater_days"]["p50"] > 30


def test_bootstrap_paths_in_range_and_2d_input():
    ix = K.stationary_paths(50, 365, 5.0, 100, np.random.default_rng(0))
    assert ix.shape == (100, 365) and ix.min() >= 0 and ix.max() < 50
    X = np.vstack([np.full(100, 0.001), np.full(100, -0.001)])
    m = K.mc_summary(X, n_paths=400, seed=3)
    assert 0.3 < m["p_loss_year"] < 0.7  # each path draws one sim row


def test_scenario_signs():
    assert K.gap_loss(500, -0.10) == 50.0 and K.gap_loss(500, 0.10) == 50.0
    assert K.gap_loss(500, 0.10, hedge_follow=1.0) == 0.0
    assert K.gap_loss(500, 0.10, hedge_follow=0.9) < K.gap_loss(500, 0.10, hedge_follow=0.5)
    assert K.funding_loss(500, -0.02) == 10.0 and K.funding_loss(500, 0.02, 3) == 30.0
    a, b = K.depeg_loss(500, 0.95), K.depeg_loss(500, 0.85, margin_usdc=500)
    assert 0 < a["leg"] < b["leg"] and abs(b["collateral"] - 75.0) < 1e-9 and b["total"] > b["leg"]
    assert K.depeg_loss(500, 1.0)["total"] == 0.0
    assert K.size_for_budget(0.1, 30) == 300 and K.size_for_budget(0.0, 30) == float("inf")
    assert K.notional_a(1000, 3, 0.5, 1.0) == 750


def test_weights_past_only_and_fixed():
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    R = pd.DataFrame({"a": rng.normal(0, 0.01, 60), "b": rng.normal(0, 0.03, 60)}, index=idx)
    R.loc[idx[:20], "b"] = np.nan
    wf = K.weights(R, "fixed")
    assert (wf.loc[idx[:20], "a"] == 1).all() and np.allclose(wf.loc[idx[20:]].to_numpy(), 0.5)
    w = K.weights(R, "ivol30")
    assert np.allclose(w.sum(axis=1), 1.0)
    R2 = R.copy()
    R2.iloc[45] = [0.5, -0.5]  # a shock on day 45 cannot move day 45's weights
    assert np.allclose(K.weights(R2, "ivol30").iloc[:46].to_numpy(), w.iloc[:46].to_numpy())
    assert w.iloc[-1]["a"] > w.iloc[-1]["b"]  # lower vol -> larger weight


def test_hac_diff_and_bh():
    rng = np.random.default_rng(0)
    d = (rng.random(400) < 0.3).astype(float)
    y = rng.normal(0, 1, 400) - 2.0 * d
    r = K.hac_diff(y, d, 5)
    assert abs(r["diff"] + 2.0) < 0.3 and r["p"] < 1e-6 and r["n_in"] == int(d.sum())
    assert K.hac_diff(y, np.zeros(400), 5)["diff"] is None
    q = K.bh([0.01, 0.04, None, 0.5])
    assert q[2] is None and q[0] <= q[1] <= q[3] <= 1


def test_daily_stop_cuts_the_day():
    pnl = np.array([-5.0, -6.0, -20.0, 3.0, 1.0, 1.0])
    day = np.array([0, 0, 0, 0, 1, 1])
    r = K.daily_stop(pnl, day, 10.0, np.full(6, 0.5))
    assert r["trigger_days"] == [0] and r["stopped"][0] == -11.0 - 0.5 and r["raw"][0] == -28.0
    assert r["stopped"][1] == r["raw"][1] == 2.0
