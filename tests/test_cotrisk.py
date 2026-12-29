"""COTRISK (block COTR) offline tests on synthetic data: panel inference, holdout tests, DeLong, Holm, the data layer's
window sums / validity rule / side logic, the point-in-time COT lookup, the crowding cap hook and the training-only PC1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.cotrisk import common as C
from ai_trader.research.cotrisk import data as D


def _panel(seed=0, T=300, M=10, beta=0.2):
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(T), M)
    m = np.tile(np.arange(M), T)
    f = rng.normal(size=T)[t]
    x = rng.normal(size=T * M)
    x2 = rng.normal(size=T * M)
    y = beta * x + 0.1 * x2 + 0.3 * m + f + rng.normal(size=T * M)
    return pd.DataFrame(dict(y=y, x=x, x2=x2, cell=m, t=t, mkt=m))


def test_dk_matches_statsmodels_groupsum():
    sm = pytest.importorskip("statsmodels.api")
    df = _panel()
    r = C.ols_within(df, "y", ["x", "x2"], "cell", "t", unit="mkt")
    W = C.within(df, ["y", "x", "x2"], "cell")
    o = sm.OLS(W.y.values, W[["x", "x2"]].values).fit(cov_type="hac-groupsum", cov_kwds={"time": df.t.values, "maxlags": 4})
    assert np.allclose([r["beta"]["x"], r["beta"]["x2"]], o.params, atol=1e-10)
    assert np.allclose([r["se_dk"]["x"], r["se_dk"]["x2"]], o.bse, rtol=0.01)       # statsmodels applies a small-sample factor
    assert r["p_gt0"]["x"] < 0.01 and r["T"] == 300 and "se_2c" in r


def test_fe_fit_predict_and_per_date_slope():
    df = _panel(beta=0.5)
    b, fe = C.fe_fit(df, "y", ["x", "x2"], "cell")
    assert abs(b[0] - 0.5) < 0.05 and len(fe) == 10
    df["res"] = df["y"] - C.fe_predict(df, ["x2"], "cell", np.array([b[1]]), fe)
    s = C.per_date_slope(df, "res", "x", "t")
    assert abs(s["mean_slope"] - 0.5) < 0.05 and s["p_gt0"] < 1e-6 and s["T"] == 300


def test_dm_and_qlike():
    rng = np.random.default_rng(1)
    x = rng.gamma(2.0, 1.0, 2000)
    good, bad = x * np.exp(rng.normal(0, 0.1, 2000)), x * 1.6
    la, lb = C.qlike(x, bad), C.qlike(x, good)
    dm = C.dm_test(la, lb, np.repeat(np.arange(200), 10))
    assert dm["mean_diff"] > 0 and dm["p_gt0"] < 0.01
    assert np.allclose(C.qlike(x, x), 0.0)


def test_delong_and_auc():
    rng = np.random.default_rng(2)
    y = rng.random(600) < 0.2
    s0 = rng.normal(size=600) + 0.5 * y
    s1 = s0 + 0.5 * y
    d = C.delong(y, s1, s0)
    assert d["auc1"] == pytest.approx(C.auc(s1, y)) and d["auc0"] == pytest.approx(C.auc(s0, y))
    assert d["diff"] > 0 and d["p_gt0"] < 0.01
    assert C.delong(y, s0, s0)["diff"] == 0.0


def test_holm_and_verdicts():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.08) and h["c"] == pytest.approx(0.5)
    assert C.seg_verdict(1.0, 0.01, 0.99) == "supports" and C.seg_verdict(-1.0, 0.99, 0.01) == "contradicts"
    assert C.seg_verdict(-1.0, 0.99, 0.01, sign=-1) == "supports"
    assert C.combine("supports", "inconclusive", -0.1) == "inconclusive" and C.combine("contradicts", "inconclusive", -0.1) == "contradicts"


def test_window_sums():
    r = np.array([np.nan, 0.1, -0.2, 0.3, -0.1, 0.05, np.nan, 0.2])
    d, u, ok = D._window_sums(r, np.array([1, 2, 4]), 1, 2)
    assert ok.tolist() == [True, True, False]
    assert d[0] == pytest.approx(0.04) and u[0] == pytest.approx(0.09)
    assert d[1] == pytest.approx(0.01) and u[1] == pytest.approx(0.09)
    d, u, ok = D._window_sums(r, np.array([0]), -1, 0)      # out of range
    assert not ok[0]


def test_valid_returns_rule():
    idx = pd.bdate_range("2001-01-01", periods=12)
    idx = idx.delete([8, 9]).insert(8, pd.Timestamp("2001-02-01"))        # a 2-week price gap before position 8
    r = pd.Series([0.01, 0.02, -2.3, 2.3, 0.01, -0.28, 0.21, 0.01, 0.03, 0.0, -0.01], index=idx)
    rc, n = D.valid_returns(r)
    assert n == {"gap": 1, "glitch": 2}
    assert rc.isna().tolist() == [False, False, True, True, False, False, False, False, True, False, False]


def test_assemble_side_logic():
    df = pd.DataFrame({"z": [2.0, -2.0], "netsign": [1.0, 1.0], "sig": [0.01, 0.01], "nd": [0.004, 0.004], "nu": [0.001, 0.001],
                       "pd20": [0.002, 0.002], "pu20": [0.003, 0.003], "rv5": [0.001, 0.001], "rv60": [0.01, 0.01], "mkt": ["A", "A"],
                       "cls": ["x", "x"], "report": pd.to_datetime(["2010-01-05", "2010-01-12"]), "year": [2010, 2010], "seg": ["IS", "IS"]})
    a = D.assemble(df)
    assert a["rsa"].tolist() == [0.004, 0.001] and a["cell"].tolist() == ["A|L", "A|S"] and a["c"].tolist() == [2.0, 2.0]
    an = D.assemble(df, side="net")
    assert an["rsa"].tolist() == [0.004, 0.004]


def test_usable_z_point_in_time(monkeypatch):
    from ai_trader.research.cotrisk import v11 as V

    monkeypatch.setitem(C.V11_COT, "XX", "XX=F")
    zt = {"XX=F": pd.DataFrame({"report": pd.to_datetime(["2020-01-07", "2020-01-14"]), "release": pd.to_datetime(["2020-01-10", "2020-01-17"]),
                                "z": [1.0, 2.0]})}
    when = pd.to_datetime(["2020-01-10", "2020-01-13", "2020-01-17", "2020-01-20", "2020-06-01"])
    Z = V.usable_z(zt, ["XX"], when)
    assert np.isnan(Z[0, 0]) and Z[1, 0] == 1.0 and Z[2, 0] == 1.0 and Z[3, 0] == 2.0 and np.isnan(Z[4, 0])       # strict, stale


def test_cap_fn():
    from ai_trader.research.cotrisk import book as B

    class P:
        iu, ju = np.array([0, 0, 1]), np.array([1, 2, 2])
        corr = np.full((1, 3), 0.5)

    Z = np.array([[2.0, -2.0, np.nan]])
    fn = B.cap_fn(P, Z)
    s, ph = fn(0, np.array([1.0, 1.0, 1.0]))          # market 0 aligned and crowded; market 1 crowded against; 2 no COT
    assert s.tolist() == [0.5, 1.0, 1.0] and 0 < ph < 1
    s, ph = fn(0, np.array([-1.0, 1.0, 1.0]))
    assert s.tolist() == [1.0, 1.0, 1.0] and ph == 1.0


def test_pc1_training_only():
    from ai_trader.research.cotrisk import badweeks as BW

    rng = np.random.default_rng(3)
    f = rng.normal(size=200)
    A = pd.DataFrame(np.outer(f, [1.0, 0.8, 0.6]) + 0.1 * rng.normal(size=(200, 3)), index=pd.date_range("2010-01-04", periods=200, freq="W-MON"))
    ex = BW.pc1_factory(A)
    s1 = ex(A.index[:100])
    A2 = A.copy()
    A2.iloc[150:] = A2.iloc[150:] * 10                # changing test weeks must not change the training fit
    s2 = BW.pc1_factory(A2)(A.index[:100])
    assert np.allclose(s1.iloc[:150], s2.iloc[:150]) and np.corrcoef(s1, f)[0, 1] > 0.95
