import numpy as np

from ai_trader.research.vvx import core as V


def test_rule_stream_timing_and_costs():
    r_next = np.array([0.01, -0.02, 0.03, 0.0])
    flat = np.array([False, True, True, False])
    out = V.rule_stream(r_next, flat, 10.0)
    # position 1 then 0, 0, 1: one switch out at t=1 and one back in at t=3 (10 bp each)
    assert np.allclose(out, [0.01, -0.001, 0.0, -0.001])


def test_max_dd_and_sharpe():
    x = np.log(np.array([1.1, 0.5, 1.0]))  # up 10 %, down 50 %, flat
    assert abs(V.max_dd(x) - 0.5) < 1e-12
    assert np.isnan(V.sharpe(np.array([0.01, 0.01, 0.01]))) or V.sharpe(np.array([0.01, 0.01, 0.01])) > 0


def test_boot_sharpe_diff_detects_better_stream():
    rng = np.random.default_rng(0)
    b = rng.normal(0.0, 0.01, 3000)
    a = b + 0.002
    r = V.boot_sharpe_diff(a, b, n_boot=199)
    assert r["diff"] > 0 and r["p_one_sided"] < 0.05


def test_no_spy_tickers():
    assert not any("SPY" in t.upper() for t in V.TICKERS)
