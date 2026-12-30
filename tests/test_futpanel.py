"""Offline tests for FUTPANEL (synthetic data only: no lake, no data files)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.futpanel import common as C
from ai_trader.research.futpanel import data as DA
from ai_trader.research.futpanel import later as L
from ai_trader.research.futpanel import rv as RV
from ai_trader.research.futpanel import traits as TR
from ai_trader.research.futpanel import vol as VO
from ai_trader.research.futpanel.premise import synth_spread


def test_inference_helpers():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1, 400)
    t = C.nw_test(x)
    assert t["t"] > 3 and t["p"] < 0.01 and t["lb95"] < 0.5 < t["ub95"] + 0.5
    g = np.repeat(np.arange(20), 20)
    c = C.cluster_test(x, g)
    assert c["G"] == 20 and c["p"] < 0.01
    assert C.cluster_test(x[:5], g[:5])["p"] is None
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert np.isclose(h["a"], 0.03) and np.isclose(h["c"], 0.06) and np.isclose(h["b"], 0.06) and h["d"] is None
    assert C.sidak(0.01, 1) == pytest.approx(0.01) and C.sidak(None, 5) is None
    ix = C.stationary_index(50, 5.0, np.random.default_rng(1))
    assert ix.min() >= 0 and ix.max() < 50
    assert C.pmax(None, 0.2, 0.1) == 0.2 and C.pmax(None) is None


def test_ar_at_matches_ols():
    rng = np.random.default_rng(2)
    x = rng.normal(size=800)
    y = 0.3 - 0.5 * x + rng.normal(0, 0.1, 800)
    ok = np.ones(800, bool)
    cs = RV._cums(x, y, ok)
    a, b, n, *_ = RV.ar_at(cs, 799)
    A = np.column_stack([np.ones(800), x])
    co, *_ = np.linalg.lstsq(A, y, rcond=None)
    assert np.isclose(a, co[0]) and np.isclose(b, co[1]) and n == 800
    assert np.isnan(RV.ar_at(cs, 100)[0])                 # < MIN_TRAIN pairs


def test_cw_and_origins():
    y, yh = np.array([1.0, -1.0]), np.array([0.5, 0.0])
    assert np.allclose(RV.cw(y, yh), y ** 2 - (y - yh) ** 2 + yh ** 2)
    rng = np.random.default_rng(3)
    S = synth_spread(3000, 0.04, rng)
    S.loc[S.index[1500], "roll"] = True
    g = S.index[1000::20]
    pos = RV.origin_positions(S, g, str(S.index[-1].date()))
    assert 1500 not in pos and np.all(np.diff(pos) > 0) and pos.max() + C.H < len(S)
    r = RV.primary_rows("A", S, g, str(S.index[-1].date()))
    assert (r["n_train"] >= C.MIN_TRAIN).all() and (r["gdate"] >= r["date"]).all()
    t = RV.cw_pool(r, reps=100)
    assert t["verdict_pass"] and t["mspe_ratio"] < 1


def test_target_uses_origin_beta():
    idx = pd.bdate_range("2010-01-04", periods=30)
    S = pd.DataFrame({"LA": np.arange(30.0), "LB": 2 * np.arange(30.0), "beta": np.full(30, 0.5)}, index=idx)
    y = DA.target(S, 20)
    assert np.allclose(y[:10], 20 - 0.5 * 40) and np.isnan(y[10:]).all()


def test_spread_frame_synthetic():
    idx = pd.bdate_range("2001-01-01", periods=400)
    rng = np.random.default_rng(4)

    def leg(p0):
        r = rng.normal(0, 0.01, 400)
        c = p0 * np.exp(np.cumsum(r))
        f = pd.DataFrame({"close": c, "r_cc": np.r_[0.0, np.expm1(np.diff(np.log(c)))], "roll": False}, index=idx)
        return f

    fr = {"ES": leg(1000.0), "NQ": leg(2000.0), "ZM": leg(300.0), "ZL": leg(40.0), "ZS": leg(900.0), "ZT": leg(105.0), "ZN": leg(115.0)}
    S = DA.spread_frame("ES_NQ", fr)
    assert np.allclose(S["x_raw"], np.log(fr["ES"]["close"]) - np.log(fr["NQ"]["close"]))
    assert np.allclose(S["x_adj"].diff().iloc[1:], S["dS"].iloc[1:])
    Cr = DA.spread_frame("CRUSH", fr)
    N = 0.022 * fr["ZM"]["close"] + 0.11 * fr["ZL"]["close"]
    assert np.allclose(Cr["x_raw"], np.log(N) - np.log(fr["ZS"]["close"] / 100))
    Z = DA.spread_frame("ZT_ZN", fr)
    assert Z["beta"].iloc[:125].isna().all() and Z["beta"].iloc[200:].notna().all()


def test_arms_run_on_synthetic():
    rng = np.random.default_rng(5)
    S = synth_spread(3500, 0.03, rng)
    g = S.index[1200::20]
    r = RV.primary_rows("A", S, g, str(S.index[-1].date()))
    a = RV.arm_adj("A", S, r)
    assert np.allclose(a, r["yhat"])                       # synthetic: x_adj == x_raw
    t = RV.arm_tar("A", S, r)
    assert np.isfinite(t).all()
    e = RV.kalman_resid(S["LA"].to_numpy() + 1.0, np.full(len(S), 0.5) + rng.normal(0, 0.001, len(S)))
    assert np.isnan(e[:250]).all() and np.isfinite(e[250:]).all()
    m, info = RV.arm_msar("A", S, r.iloc[:20].reset_index(drop=True))
    assert np.isfinite(m).all() and info["fits"] + info["fail"] >= 1


def test_mon_state_machine():
    rng = np.random.default_rng(6)
    S = synth_spread(2500, 0.02, rng, start="2003-01-01")
    pa = 100 * np.exp(S["LA"])
    fr = {"AAA": pd.DataFrame({"close": pa, "adj": pa, "rollcost": False}, index=S.index),
          "BBB": pd.DataFrame({"close": 100.0, "adj": 100.0, "rollcost": False}, index=S.index)}
    DA.SPREADS.append(("SYN", "synthetic", ("AAA", 1.0), "BBB", "fixed"))
    try:
        uni = {"AAA": (None, "X", "F", "USD", 10, 0.01, "", 0), "BBB": (None, "X", "F", "USD", 10, 0.01, "", 0)}
        m = RV.mon_spread("SYN", S, fr, uni, start="2005-01-03")
    finally:
        DA.SPREADS.pop()
    pos = m["pos"].to_numpy()
    z = m["z"].to_numpy()
    ent = np.flatnonzero((np.diff(pos) != 0) & (pos[1:] != 0)) + 1
    assert len(ent) > 3
    for i in ent:                                            # filled one session after an extreme z
        assert abs(z[i - 1]) >= C.ZIN and np.sign(pos[i]) == -np.sign(z[i - 1])
    assert (m["cost"] >= 0).all() and m["cost"].sum() > 0
    assert m["gross"].sum() > 0                              # a strongly mean-reverting synthetic spread earns gross


def test_hl_and_pair_test():
    rng = np.random.default_rng(7)
    S = synth_spread(3000, 0.02, rng, start="2005-01-03")
    w = TR.hl_window(S["LA"], S["LB"], "2005-01-01", "2016-12-31")
    assert abs(w["kappa"] - 0.0202) < 0.01 and w["half_life"] > 0
    u = [f"M{i}|M{j}" for i in range(9) for j in range(i + 1, 9)]
    k = rng.normal(size=len(u))
    X = rng.normal(size=(len(u), 2))
    t = TR.pair_test(k, k + rng.normal(0, 0.05, len(u)), X, X, u, reps=200)
    assert TR.hl_is_rule(t)["verdict"] == "supports" and TR.hl_new_rule(t)["verdict"] == "supports"
    t2 = TR.pair_test(k, rng.normal(size=len(u)), X, rng.normal(size=(len(u), 2)), u, reps=200)
    assert TR.hl_is_rule(t2)["verdict"] in ("inconclusive", "contradicts")
    pr = TR.within_class_pairs(["A", "B", "C"], {"A": "x", "B": "x", "C": "y"})
    assert pr == [("A", "B")]


def test_sig_origins_and_window():
    class Pre:
        pass

    T = 300
    p = Pre()
    p.dates = pd.bdate_range("2010-01-04", periods=T)
    p.has_bar = np.ones((T, 1), bool)
    p.raw = np.full((T, 1), 100.0)
    rng = np.random.default_rng(8)
    p.ret = rng.normal(0, 0.01, (T, 1))
    p.mult = np.array([10.0])
    p.fx = np.ones((T, 1))
    p.sigma = np.full((T, 1), 0.01 * 100 * 10 * np.sqrt(252))      # exact daily USD sd 10
    o = TR.sig_origins(p, 0)
    D = p.ret[1:, 0] * 100 * 10
    assert np.isclose(o["RV"][0], np.sum(D[:20] ** 2)) and np.isnan(o["RV"][-20:]).all()
    assert np.allclose(o["F"], 20 * 100.0) and np.allclose(o["rel"], 0.01)
    w = TR.sig_window(o, "2010-01-01", "2011-12-31")
    assert w["n"] == T - 20 and abs(w["b_level"]) < 0.1


def test_vol_forecasts_synthetic():
    n = 2600
    idx = pd.bdate_range("2004-01-02", periods=n)
    rng = np.random.default_rng(9)
    lv = np.zeros(n)
    for t in range(1, n):
        lv[t] = 0.98 * lv[t - 1] + rng.normal(0, 0.1)
    sd = 0.01 * np.exp(lv)
    r = rng.normal(0, sd)
    c = 100 * np.exp(np.cumsum(r))
    o = c * np.exp(-r * 0.5)
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, sd * 0.5)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, sd * 0.5)))
    F = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "r": np.r_[np.nan, r[1:]], "g": np.r_[np.nan, np.log(o[1:] / c[:-1])],
                      "v11_sd": sd, "roll": False, "bad": False}, index=idx)
    df = VO.market_forecasts("SYN", 5, F=F)
    assert len(df) > 500 and np.isfinite(df[["q_CC", "q_GK", "q_V11"]].to_numpy()).all()
    assert (df[["q_CC", "q_GK", "q_V11"]] >= -1e-12).all().all()
    df2 = df.copy()
    df2["code"] = np.where(np.arange(len(df2)) % 2 == 0, "A", "B")
    t = VO.gain_test(df2, "V11", "CC", 5, reps=100)
    assert t["markets"] == 2 and t["n"] == len(df2)
    assert np.allclose(VO.rv_target(np.array([np.nan, 1.0, 2.0, 3.0]), 2)[:2], [5.0, 13.0])


def test_later_refuses_before_read_date_and_without_pins():
    with pytest.raises(SystemExit):
        L._gate(datetime(2027, 6, 1, tzinfo=UTC), allow_changed=False)


def test_pins_stable_and_complete():
    a = L.pins()
    assert a == L.pins() and "futpanel.rv.cw_pool" in a and "file:v11u/fastv11.py" in a
    if L.PINS:
        assert set(a) == set(L.PINS)


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_pca_arm_and_collinearity():
    rng = np.random.default_rng(10)
    n = 3000
    idx = pd.bdate_range("2003-01-01", periods=n)
    f1, f2 = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    cols = {f"G{i}": f1 + rng.normal(0, 0.005, n) for i in range(6)} | {f"H{i}": f2 + rng.normal(0, 0.005, n) for i in range(6)}
    cols["AAA"], cols["BBB"] = f1 + rng.normal(0, 0.005, n), f1 + rng.normal(0, 0.005, n)
    R = pd.DataFrame(cols, index=idx)
    cl = RV.clusters_at(R, 2012)
    mem = cl["members"][cl["label"]["AAA"]]
    assert cl and all(m[0] in "GAB" for m in mem)            # AAA clusters with the f1 group only
    col = RV.collinearity(cl["corr"])
    assert col["cond"] >= 1 and col["vif_max"] >= 1
    S = synth_spread(n, 0.03, rng, start="2003-01-01")
    g = S.index[2300::20]
    r = RV.primary_rows("SYN", S, g, str(S.index[-1].date()))
    DA.SPREADS.append(("SYN", "synthetic", ("AAA", 1.0), "BBB", "fixed"))
    try:
        out = RV.arm_pca("SYN", S, r, R, {y: RV.clusters_at(R, y) for y in set(r["date"].dt.year)})
    finally:
        DA.SPREADS.pop()
    assert np.isfinite(out).all()
