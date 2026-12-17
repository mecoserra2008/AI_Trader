"""RGM core: point-in-time regime labels, strategy timing, persistence stats, multiple-testing helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research import rgm_core as C

BLOCS = {"EQ": ["e1", "e2"], "MET": ["m1", "m2"], "OIL": ["o1"]}


def _px(n: int = 700, seed: int = 0, drift: dict | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    cols = ["e1", "e2", "m1", "m2", "o1"]
    mu = np.array([(drift or {}).get(c, 0.0) for c in cols])
    r = rng.standard_t(5, size=(n, len(cols))) * 0.01 + mu
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)


def _feat(px):
    r = C.returns(px)
    sig = C.ewma_sigma(r)
    live = C.live_mask(r)
    return r, sig, live


def test_returns_are_log_and_skip_gaps():
    px = pd.DataFrame({"a": [100.0, np.nan, 110.0, 121.0]}, index=pd.bdate_range("2020-01-01", periods=4))
    r = C.returns(px)["a"]
    assert np.isnan(r.iloc[1])
    assert r.iloc[2] == pytest.approx(np.log(1.1))
    assert r.iloc[3] == pytest.approx(np.log(1.1))


def test_zscore_and_regimes_point_in_time():
    px = _px()
    r, sig, live = _feat(px)
    Z = C.bloc_scores(C.zscore(r, sig, 63, live), BLOCS)
    A = C.regime_A(Z)
    u = C.std_returns(r, sig, live)
    Dn, _ = C.regime_D(u, BLOCS, Z)
    t = 500
    px2 = px.copy()
    px2.iloc[t + 1:] *= np.exp(np.linspace(0, 2, len(px) - t - 1))[:, None]   # rewrite the future
    r2, sig2, live2 = _feat(px2)
    Z2 = C.bloc_scores(C.zscore(r2, sig2, 63, live2), BLOCS)
    A2 = C.regime_A(Z2)
    D2, _ = C.regime_D(C.std_returns(r2, sig2, live2), BLOCS, Z2)
    pd.testing.assert_series_equal(A.iloc[: t + 1], A2.iloc[: t + 1])
    pd.testing.assert_series_equal(Dn.iloc[: t + 1], D2.iloc[: t + 1])
    pd.testing.assert_frame_equal(Z.iloc[: t + 1], Z2.iloc[: t + 1])


def test_regime_A_logic():
    Z = pd.DataFrame({"EQ": [1, 1, -1, np.nan], "MET": [1, 1, 1, 1], "OIL": [-1, 1, -1, -1]}, dtype=float)
    A = C.regime_A(Z)
    assert A.iloc[0] == True  # noqa: E712
    assert A.iloc[1] == False  # noqa: E712
    assert A.iloc[2] == False  # noqa: E712
    assert pd.isna(A.iloc[3])


def test_regime_A_detects_a_planted_regime():
    px = _px(n=900, drift={"e1": 0.005, "e2": 0.005, "m1": 0.005, "m2": 0.005, "o1": -0.005})
    r, sig, live = _feat(px)
    A = C.regime_A(C.bloc_scores(C.zscore(r, sig, 63, live), BLOCS))
    assert A.dropna().astype(float).mean() > 0.9


def test_backtest_two_day_lag_and_costs():
    idx = pd.bdate_range("2020-01-01", periods=6)
    r = pd.DataFrame({"a": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]}, index=idx)
    W = pd.DataFrame({"a": [1.0]}, index=[idx[1]])
    bt = C.backtest(W, r, {"a": 10.0})
    assert bt["gross"].iloc[:3].abs().sum() == 0          # signal at idx1 -> first earning day idx3
    assert bt["gross"].iloc[3] == pytest.approx(0.03)
    assert bt["cost"].iloc[3] == pytest.approx(0.001)
    assert bt["cost"].iloc[4] == 0


def test_vol_target_hits_target():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2018-01-01", periods=600)
    r = pd.DataFrame({"a": rng.normal(0, 0.02, 600)}, index=idx)
    W = pd.DataFrame({"a": 1.0}, index=idx)
    vt = C.vol_target(W, r, idx[[400]])
    assert vt.iloc[0, 0] * 0.02 * np.sqrt(252) == pytest.approx(0.10, rel=0.25)


def test_strategy_weights_signs():
    px = _px(n=800, drift={"e1": 0.002, "e2": 0.002, "m1": 0.002, "m2": 0.002, "o1": -0.003})
    px = px.rename(columns={"m1": "GLD", "o1": "USO"})
    blocs = {"EQ": ["e1", "e2"], "MET": ["GLD", "m2"], "OIL": ["USO"]}
    r, sig, live = _feat(px)
    z126 = C.zscore(r, sig, 126, live)
    last = px.index[-1]
    assert (C.strategy_weights("S1", px, sig, live, z126, blocs).loc[last, ["e1", "GLD"]] > 0).all()
    s2 = C.strategy_weights("S2", px, sig, live, z126, blocs).loc[last]
    assert s2["GLD"] > 0 and s2["USO"] < 0
    s3 = C.strategy_weights("S3", px, sig, live, z126, blocs).loc[last]
    assert s3["USO"] < 0 and s3["e1"] > 0
    s4 = C.strategy_weights("S4", px, sig, live, z126, blocs).loc[last]
    assert (s4 > 0).sum() == 2 and (s4 < 0).sum() == 2 and s4["USO"] < 0
    s5 = C.strategy_weights("S5", px, sig, live, z126, blocs).loc[last]
    assert s5["USO"] < 0 and (s5.drop("USO") == 0).all()


def test_spells_and_transition():
    on = pd.Series([0, 1, 1, 1, 0, 0, 1, 1, 0], dtype=float).astype(bool)
    sp = C.spells(on)
    assert list(sp.days) == [3, 2]
    tr = C.transition(on, 1)
    assert tr["p_on_given_on"] == pytest.approx(3 / 5)
    assert tr["p_on_given_off"] == pytest.approx(2 / 3)


def test_holm_bh_and_nw():
    p = {"a": 0.01, "b": 0.04, "c": 0.03}
    h = C.holm(p)
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    q = C.bh(p)
    assert q["a"] == pytest.approx(0.03) and q["b"] == pytest.approx(0.04)
    x = np.random.default_rng(2).normal(0.1, 1, 5000)
    assert C.nw_mean(x)["t"] == pytest.approx(0.1 * np.sqrt(5000), rel=0.3)


def test_nw_diff_matches_statsmodels_hac():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(3)
    d = pd.Series((rng.random(800) > 0.6).astype(float))
    y = pd.Series(0.2 * d + rng.normal(0, 1, 800)).rolling(3, min_periods=1).mean()
    ours = C.nw_diff(y, d, lags=10)
    m = sm.OLS(y, sm.add_constant(d)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    assert ours["b"] == pytest.approx(float(m.params.iloc[1]))
    assert ours["t"] == pytest.approx(float(m.tvalues.iloc[1]), rel=1e-6)
