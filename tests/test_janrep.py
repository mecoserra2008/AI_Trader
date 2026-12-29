"""Offline tests for the JANREP frozen code (later reads AUD-TFSIG-SESS-L, AUD-ER-FUND-L, TRT-BASISSD-L, TRT-RV4HL-L) and the
IDEATION-11 exact-check helpers. No lake, journal or network access."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.ideation11 import dchecks as D
from ai_trader.research.janrep import common as C
from ai_trader.research.janrep import frozen as F


def _ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def test_frozen_inputs_hash_and_values():
    fac = C.factors()
    assert abs(fac["stock_etf"]["us_cash"]["f"] - 2.051309567308735) < 1e-15
    assert abs(fac["stock_etf"]["weekend"]["f"] - 0.25596767812518734) < 1e-15
    assert len(fac["stock_etf_symbols"]) == 30 and "SPYUSDT" not in fac["stock_etf_symbols"]
    for arm in ("stock_etf", "commodity"):
        for s, v in fac[arm].items():
            assert abs(math.exp(v["L"]) - v["f"]) < 1e-12, (arm, s)
    base = C.rv4hl_base()
    assert sum(1 for p in base["pairs"] if p["n"] >= 10) == 60


def test_session_2027_closures_and_2026_identity():
    from ai_trader.research.tfrisk.common import session_of as tf

    s = C.session_of(np.array([_ms(2027, 1, 18, 15), _ms(2027, 2, 15, 15), _ms(2027, 1, 19, 15), _ms(2027, 1, 2, 15), _ms(2027, 1, 4, 13)]))
    assert list(s) == ["closed_weekday", "closed_weekday", "us_cash", "weekend", "extended"]
    t = np.arange(_ms(2026, 1, 1), _ms(2026, 12, 31), 5 * C.H1 + 7 * C.MIN)
    assert (C.session_of(t) == tf(t)).all()


def test_qlike_diff():
    r, s, f = np.array([0.0, 0.02]), np.array([0.01, 0.01]), np.array([2.0, 0.5])
    direct = (np.log(s**2) + r**2 / s**2) - (np.log(f * s**2) + r**2 / (f * s**2))
    assert np.allclose(F.qlike_diff(r, s, f), direct)
    assert np.allclose(F.qlike_diff(r, s, np.ones(2)), 0.0)


def test_cluster_mean_test_and_rule():
    rng = np.random.default_rng(0)
    d = rng.normal(0.2, 1.0, 5000)
    cl = np.repeat(np.arange(500), 10)
    q = F.cluster_mean_test(d, cl, n_boot=400)
    assert q["lb95"] < q["mean"] < q["ub95"] and q["p_dm"] < 0.05
    assert F.cluster_mean_test(np.array([]), np.array([]))["n"] == 0
    ok = F.tfsig_rule({"mean": 0.2, "lb95": 0.1, "ub95": 0.3, "p_dm": 0.001}, {"p_tost": 0.01})
    assert ok["verdict"] == "supports"
    small = F.tfsig_rule({"mean": 0.03, "lb95": 0.01, "ub95": 0.05, "p_dm": 0.001}, {"p_tost": 0.01})
    assert small["verdict"] == "inconclusive"
    worse = F.tfsig_rule({"mean": -0.2, "lb95": -0.3, "ub95": -0.1, "p_dm": 1.0}, {"p_tost": 0.01})
    assert worse["verdict"] == "contradicts"


def test_trait_rule_and_holm():
    assert F.trait_rule(0.6, 0.001, 0.35, 0.9)["verdict"] == "supports"
    assert F.trait_rule(0.45, 0.001, 0.35, 0.4)["verdict"] == "inconclusive"
    assert F.trait_rule(0.1, 0.4, -0.2, 0.01)["verdict"] == "contradicts"
    h = F.holm({"a": 0.01, "b": 0.04})
    assert h == {"a": 0.02, "b": 0.04}


def test_coin_series_window_grid():
    import polars as pl

    df = pl.DataFrame({"ms": [0, 120_000], "coin": ["BTC", "BTC"], "b_hl": [1.0, 2.0]})
    t, b = F.coin_series_window(df, "BTC", "hl", 0, 180_000)
    assert list(t) == [0, 60_000, 120_000] and b[0] == 1.0 and np.isnan(b[1]) and b[2] == 2.0


def test_ideation11_prior_any_and_adverse():
    a = np.array([0, 1, 0, 0, 0], bool)
    assert list(D.prior_any(a, 2)) == [False, False, True, True, False]
    assert list(D.prior_any(a, 2, inclusive=True)) == [False, True, True, True, False]
    n = 1500
    mid = np.full(n, 100.0)
    cov = np.ones(n)
    rng = np.random.default_rng(3)
    ofi = rng.normal(0, 1, n)
    ofi[1400], ofi[1450] = -50.0, 50.0
    al, as_, us = D.as1_adverse(mid, ofi, cov)
    assert al[1400] and not as_[1400] and as_[1450] and not al[1450] and us.all()
