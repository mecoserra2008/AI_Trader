"""Offline tests for UNTESTED-1 helpers (no lake reads)."""

from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.untested1.common import holm, nw_t, ols_hac, sidak


def test_holm_monotone_and_capped():
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(h["a"] - 0.03) < 1e-12
    assert abs(h["c"] - 0.06) < 1e-12
    assert abs(h["b"] - 0.06) < 1e-12
    assert all(v <= 1 for v in holm({"x": 0.9, "y": 0.8}).values())


def test_sidak():
    assert abs(sidak(0.01, 1) - 0.01) < 1e-12
    assert sidak(0.001, 1000) > 0.6


def test_nw_t_iid_matches_t():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1, 400)
    r = nw_t(x, 0)
    t_iid = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert abs(r["t"] - t_iid) < 1e-9
    assert r["p_gt"] < 1e-6


def test_ols_hac_recovers_slope():
    rng = np.random.default_rng(1)
    x = rng.normal(size=2000)
    y = 1 + 2 * x + rng.normal(size=2000)
    r = ols_hac(y, np.column_stack([np.ones(2000), x]), 5)
    assert abs(r["beta"][1] - 2) < 0.1
    assert r["r2"] > 0.7


def test_analog_pick_respects_exclusion_and_spacing():
    from ai_trader.research.untested1.analogs import pick
    n = 900
    d0 = date(2022, 1, 1)
    rng = np.random.default_rng(2)
    df = pl.DataFrame({"d": [d0 + timedelta(days=i) for i in range(n)], "f1": rng.normal(size=n), "f2": rng.normal(size=n),
                       "fwd_r7": rng.normal(size=n), "fwd_rv7": rng.random(n)})
    an = pick(df, ["f1", "f2"])
    assert an is not None and an.height == 12
    days = sorted(an["d"].to_list())
    assert max(days) <= df["d"][-1] - timedelta(days=45)
    assert all((b - a).days >= 21 for a, b in zip(days, days[1:], strict=False))
