"""INTAKE3 offline tests: greeks, HAC / Driscoll-Kraay OLS, point-in-time regimes, the GEX state machine, the VCF lag rule,
the FSKEW leg weights and BH."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C
from ai_trader.research.intake3 import fskew as FS
from ai_trader.research.intake3 import gex as G
from ai_trader.research.intake3 import vcf as VC


def _bs_call(S, K, sig, tau):
    from scipy.stats import norm

    d1 = (np.log(S / K) + 0.5 * sig * sig * tau) / (sig * np.sqrt(tau))
    return S * norm.cdf(d1) - K * norm.cdf(d1 - sig * np.sqrt(tau))


def test_greeks_match_finite_differences():
    S, K, sig, tau, h = 100.0, 105.0, 0.6, 0.1, 1e-3
    g_fd = (_bs_call(S + h, K, sig, tau) - 2 * _bs_call(S, K, sig, tau) + _bs_call(S - h, K, sig, tau)) / h ** 2
    v_fd = (_bs_call(S, K, sig + 1e-5, tau) - _bs_call(S, K, sig - 1e-5, tau)) / 2e-5
    assert abs(float(C.bs_gamma(S, K, sig, tau)) - g_fd) < 1e-5
    assert abs(float(C.bs_vega(S, K, sig, tau)) - v_fd) < 1e-4
    assert float(C.bs_gamma(S, K, 0.0, tau)) == 0.0


def test_ols_hac_recovers_slope_and_dk_equals_nw_with_one_row_per_time():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    y = 0.5 * x + rng.normal(size=500)
    X = np.column_stack([x, np.ones(500)])
    a = C.ols_hac(y, X, None, 5)
    b = C.ols_hac(y, X, np.arange(500), 5)
    assert abs(a["b"][0] - 0.5) < 0.15
    assert np.allclose(a["se"], b["se"])
    # duplicated rows per time id: DK groups them, so T halves
    X2, y2, g2 = np.vstack([X, X]), np.r_[y, y], np.r_[np.arange(500), np.arange(500)]
    c = C.ols_hac(y2, X2, g2, 5)
    assert c["T"] == 500 and np.isclose(c["b"][0], a["b"][0])


def test_regime_uses_past_values_only():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    r1 = C.trailing_quantile_regime(x, 90, 60)
    x2 = x.copy()
    x2[200:] = 100.0
    r2 = C.trailing_quantile_regime(x2, 90, 60)
    assert np.array_equal(np.nan_to_num(r1[:200], nan=9), np.nan_to_num(r2[:200], nan=9))
    assert np.isnan(r1[:60]).all()


def test_gex_state_machine_signs_and_coverage():
    st = pd.DataFrame(columns=G.STATE_COLS).astype({"pos": float, "pos_nb": float, "iv": float, "iv_ts": float, "exp_ms": "int64", "K": float, "cp": "int8"})
    exp = C.ms_of(date(2025, 3, 1), 8)
    old = pd.DataFrame({"ts": [C.ms_of(date(2024, 11, 21), 1)], "instrument": ["BTC-OLD-C"], "exp_ms": [exp], "K": [100000.0], "cp": [1], "iv": [50.0],
                        "index": [100000.0], "side": [1], "amount": [2.0], "block": [False], "combo": [False]})
    st = G.apply(st, old, date(2024, 11, 21))
    new = old.assign(ts=C.ms_of(date(2024, 12, 5), 1), instrument="BTC-NEW-C", side=-1, amount=1.0, block=True)
    st = G.apply(st, new, date(2024, 12, 5))
    snap = G.snapshot(st, C.ms_of(date(2024, 12, 6), 8), 100000.0)
    # customers net long 2 (old) and short 1 (new, a block): dealers short gamma overall
    assert snap["G"] < 0
    assert snap["G_cov"] > 0            # only the new instrument (customer short) counts as covered
    assert snap["G_nb"] < snap["G"]     # the block is excluded from pos_nb: dealers even shorter gamma
    assert 0.6 < snap["share_pre"] < 0.7
    n_nb, n_all = G.nbp(pd.concat([old, new]))
    assert n_nb > 0 and n_all < n_nb


def test_vcf_exposure_uses_vol_through_t_minus_2():
    idx = pd.bdate_range("2000-01-03", periods=400)
    rng = np.random.default_rng(3)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=idx)
    a = VC.flow_frame(c)
    c2 = c.copy()
    c2.iloc[-2:] = c2.iloc[-3] * np.array([1.2, 0.7])        # shock the last two returns
    b = VC.flow_frame(c2)
    assert np.isclose(a["E"].iloc[-1], b["E"].iloc[-1])
    assert not np.isclose(a["z"].iloc[-1], b["z"].iloc[-1])


def test_fskew_weights_legs():
    sig = pd.DataFrame({"skew": np.linspace(-2, 2, 15), "sig60": np.linspace(0.01, 0.03, 15)}, index=[f"m{i}" for i in range(15)])
    w = FS.weights(sig)
    assert np.isclose(w[w > 0].sum(), 1.0) and np.isclose(w[w < 0].sum(), -1.0)
    assert (w[["m0", "m1", "m2", "m3", "m4"]] > 0).all() and (w[["m10", "m11", "m12", "m13", "m14"]] < 0).all()
    assert FS.weights(sig.iloc[:11]) is None


def test_bh():
    r = C.bh({"a": 0.01, "b": 0.04, "c": 0.5}, 0.10)
    assert r["a"]["reject"] and r["b"]["reject"] and not r["c"]["reject"]
    assert np.isclose(r["b"]["q_bh"], 0.06)
