"""Offline tests for MACRODEC (synthetic data only; no lake, no network, no research outputs read)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.macrodec import common as C


def test_ewm_var_strictly_before():
    x = np.arange(1.0, 101.0)
    v = C.ewm_var_before(x, 10.0, 5)
    assert np.isnan(v[:5]).all()
    assert v[5] == pytest.approx(np.mean(x[:5] ** 2))
    y = x.copy()
    y[50:] = 1e6                                   # a later shock must not move earlier values
    w = C.ewm_var_before(y, 10.0, 5)
    assert np.allclose(v[:51], w[:51], equal_nan=True)
    assert w[51] > v[51]


def test_monthly_std_counts_and_units():
    idx = pd.bdate_range("2020-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    l = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx.astype("datetime64[ms]"))
    m = C.monthly_std(l)
    assert len(m) == 12
    assert m["n"].sum() == len(idx)
    assert np.isnan(m["sig"].iloc[0]) and np.isfinite(m["sig"].iloc[-1])
    assert C.ns_index(l.index).dtype == "datetime64[ns]"


def test_coef_c_recovers_quadratic_and_boot_identity():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(400)
    v = 0.1 + 0.3 * e + 0.2 * e * e + 0.01 * rng.standard_normal(400)
    assert C.coef_c(v, e) == pytest.approx(0.2, abs=0.01)
    assert C.coef_c_many(np.stack([v, 2 * v]), e) == pytest.approx([C.coef_c(v, e), 2 * C.coef_c(v, e)])
    idx = np.tile(np.arange(400), (3, 1))
    assert C.coef_c_boot(v, e, idx) == pytest.approx([C.coef_c(v, e)] * 3, abs=1e-8)


def test_sb_idx_shape_and_range():
    idx = C.sb_idx(50, 20, 6.0, np.random.default_rng(2))
    assert idx.shape == (20, 50) and idx.min() >= 0 and idx.max() < 50


def test_smile_and_tail_verdicts():
    per = {"E05": 0.1, "P1": -0.1, "P23": 0.05}
    assert C.smile_verdict(0.2, per, -0.1, 0.1) == "supports"
    assert C.smile_verdict(0.2, {"E05": 0.1, "P1": -0.1, "P23": -0.05}, -0.1, 0.1) == "inconclusive"
    assert C.smile_verdict(-0.2, per, -0.1, 0.1) == "contradicts"
    assert C.tail_verdict(0.5, -0.3, 0.3) == "supports"
    assert C.tail_verdict(-0.5, -0.3, 0.3) == "contradicts"
    assert C.tail_verdict(0.1, -0.3, 0.3) == "inconclusive"


def test_lines_and_p_values():
    fams = {"a": np.linspace(-1, 1, 1001), "b": np.linspace(-2, 2, 1001)}
    ln = C.lines_of(fams)
    assert ln["hi"] == pytest.approx(C.q(fams["b"], C.HI_Q)) and ln["lo"] == pytest.approx(C.q(fams["b"], C.LO_Q))
    assert C.p_hi(1.5, fams) > C.p_hi(1.5, {"a": fams["a"]})


def test_fred_asof_point_in_time_and_revisions():
    d = pd.DataFrame({"obs": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"]),
                      "eff": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-05"]),
                      "value": [1.0, 2.0, 9.0], "revision": [0, 0, 1]}).sort_values("eff").reset_index(drop=True)
    ts = pd.DatetimeIndex([pd.Timestamp("2020-01-01 12:00"), pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-06")])
    out = C.fred_asof(d, ts)
    assert np.isnan(out[0])                         # nothing effective yet
    assert out[1] == 1.0 and out[2] == 2.0
    assert out[3] == 2.0                            # the revision of an older obs does not replace the newer obs


def test_gap_and_vol_matched():
    rng = np.random.default_rng(3)
    n = 300
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    sh = np.zeros(n, bool)
    sh[:30] = True
    y2 = y.copy()
    y2[sh] = x[sh]                                  # perfect tie in shock weeks
    assert C.gap(x, y2, sh) > 0.8
    pl = C.vol_matched(x, y, sh, np.abs(x), 50, rng)
    assert pl.shape == (50,) and np.isfinite(pl).all()
    bt = C.gap_boot(x, y, sh, C.sb_idx(n, 10, 8.0, rng))
    assert bt.shape == (10,)


def test_fit_factor_finds_two_blocks():
    rng = np.random.default_rng(4)
    n = 600
    f1, f2 = rng.standard_normal(n), rng.standard_normal(n)
    Z = pd.DataFrame({"ES": f1 + 0.3 * rng.standard_normal(n), "NQ": f1 + 0.3 * rng.standard_normal(n),
                      "VIX": -f1 + 0.5 * rng.standard_normal(n), "DGS2": f2 + 0.3 * rng.standard_normal(n),
                      "DFII10": f2 + 0.3 * rng.standard_normal(n)})
    fit = C.fit_factor(Z)
    big = fit["clusters"][fit["largest"]]
    assert set(big["members"]) == {"ES", "NQ", "VIX"}
    s = C.factor_scores(Z, fit)
    assert np.corrcoef(s, f1)[0, 1] > 0.9           # oriented with ES


def test_guard_refuses_outside_outputs():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
