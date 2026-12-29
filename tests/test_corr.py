"""CORR (block CORR, bbbbc9e): offline synthetic tests of the realised-correlation, model, test and book helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.corr import common as C
from ai_trader.research.corr import models as M


def _equicorr(T, n, rho, seed=0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.full((n, n), rho) + np.eye(n) * (1 - rho))
    return rng.standard_normal((T, n)) @ L.T


def test_pair_corr_matches_numpy_and_handles_missing():
    Z = _equicorr(400, 4, 0.3)
    Cm = C.pair_corr(Z)
    assert np.allclose(Cm[0, 1], np.corrcoef(Z[:, 0], Z[:, 1])[0, 1])
    Z[:200, 3] = np.nan
    Cm = C.pair_corr(Z, min_frac=0.7)
    assert np.isnan(Cm[0, 3]) and np.isfinite(Cm[0, 1])
    Cm = C.pair_corr(Z, min_frac=0.4)
    ok = np.isfinite(Z[:, 0]) & np.isfinite(Z[:, 3])
    assert np.allclose(Cm[0, 3], np.corrcoef(Z[ok, 0], Z[ok, 3])[0, 1])


def test_dm_sign_and_verdict():
    rng = np.random.default_rng(1)
    lb = rng.chisquare(1, 600)
    lm = lb * 0.8
    t = C.dm(lm, lb)
    assert t["mean_d"] < 0 and t["p_lt"] < 0.05
    v = C.seg_verdict({"a": t, "b": C.dm(lm, lb * 0.9)})
    assert v["verdict"] == "supports"
    v = C.seg_verdict({"a": C.dm(lb, lm)})
    assert v["verdict"] == "contradicts"
    assert C.overall("supports", "inconclusive") == "inconclusive"


def test_dcc_recovers_constant_and_dynamic_correlation():
    Z = _equicorr(4000, 4, 0.4, seed=2)
    f = M.fit_dcc(Z, 0, 4000)
    assert f["a"] < 0.01
    yd, yo = M.dcc_state(Z, f, 4000)
    iu, ju = M.pairs(4)
    r = M.dcc_window_mean(yd[-1], yo[-1], f["Qbar"][iu, ju], f["phi"], 2, 169)
    assert abs(r.mean() - 0.4) < 0.06


def test_ewma_unbiased_on_average():
    Z = _equicorr(3000, 4, 0.4, seed=3)
    iu, ju = M.pairs(4)
    R = M.ewma_corr_at(Z, np.arange(500, 3000, 25))
    assert abs(np.nanmean(R[:, iu, ju]) - 0.4) < 0.05


def test_har_is_purged():
    n = 400
    ns = (pd.date_range("2022-01-01", periods=n, freq="D").as_unit("ns").asi8)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((n, 1))
    y = 0.5 * x[:, 0] + rng.standard_normal(n) * 0.1
    ev = np.zeros(n, bool)
    ev[300] = True
    f, co = M.har_forecasts(y, x, ns, 7, ev, min_rows=50)
    assert co[0][2] == 294                                   # only origins o with o + 7 d <= d (0 .. 293)
    assert np.isfinite(f[300])


def test_multiple_testing_and_mcs():
    p = {"a": 0.01, "b": 0.04, "c": 0.5}
    assert C.bh(p)["a"] == pytest.approx(0.03)
    assert C.holm(p)["b"] == pytest.approx(0.08)
    rng = np.random.default_rng(5)
    base = rng.chisquare(1, 500)
    out = C.mcs({"good": base * 0.5, "bad": base * 2.0, "mid": base}, reps=200)
    assert "good" in out["set"] and "bad" not in out["set"]


def test_guard_refuses_lake(tmp_path):
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_corr4_losses_and_shift():
    from ai_trader.research.corr import corr4 as K

    R = np.array([[1, 0.3, 0.1], [0.3, 1, 0.2], [0.1, 0.2, 1.0]])
    assert K.stein(R, R) == pytest.approx(0.0, abs=1e-9)
    assert K.stein(np.eye(3), R) > 0
    S = K.shift(R, 0.2)
    assert np.allclose(np.diag(S), 1.0) and S[0, 1] > R[0, 1]
    assert np.all(np.linalg.eigvalsh(K.nearest_corr(np.array([[1, 0.99, -0.99], [0.99, 1, 0.99], [-0.99, 0.99, 1.0]]))) > 0)


def test_book_g_rule_only_cuts_and_uses_previous_origin():
    from ai_trader.research.corr import book as B

    idx = pd.date_range("2022-01-01", periods=5, freq="D")
    fc = pd.DataFrame({"harx": np.arctanh([0.2, 0.6, 0.9, 0.1, 0.5]), "rho_60d": [0.4] * 5}, index=idx)
    g = B.g_series(fc, "harx", idx)
    assert g.iloc[0] == 1.0                                  # no origin d - 1 for the first day
    assert g.iloc[1] == 1.0                                  # origin 0: forecast 0.2 < trailing 0.4 -> no cut
    assert g.iloc[3] < g.iloc[2] < 1.0                       # origins 1 (0.6) and 2 (0.9): cuts, deeper for 0.9
    assert g.min() >= B.G_MIN
    assert B.div(np.array([1.0]))[0] == pytest.approx(1.0) and B.div(np.array([0.0]))[0] == pytest.approx(1 / 7)
