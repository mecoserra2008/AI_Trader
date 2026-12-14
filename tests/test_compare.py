"""CMP compare_build: point-in-time factors, lagged vol matching, regression algebra (synthetic data, no lake access)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import compare_build as C


def _grid(R: int = 160, K: int = 12, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    syms = ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, K)]
    day0 = C.d2i(date(2022, 1, 1))
    f64 = {
        "ret": rng.normal(0, 0.03, (R, K)),
        "fund": rng.normal(1e-4, 3e-4, (R, K)),
        "elig_l": np.ones((R, K)),
        "score_XSMOM30": rng.normal(0, 0.2, (R, K)),
        "medto": rng.lognormal(17, 1, (R, K)),
    }
    return {"f64": f64, "i64": {"day": np.arange(day0, day0 + R, dtype=np.int64)}, "meta": {"syms": syms}}


def _copy(d: dict) -> dict:
    return {"f64": {k: v.copy() for k, v in d["f64"].items()}, "i64": dict(d["i64"]), "meta": d["meta"]}


def test_factors_point_in_time_future_rows_do_not_leak():
    d = _grid()
    base = C.factor_panel(d).dropna(how="all")
    t = 120
    d2 = _copy(d)
    rng = np.random.default_rng(1)
    for k in ("ret", "fund", "score_XSMOM30", "medto"):
        d2["f64"][k][t + 1:] = rng.normal(0, 1, d2["f64"][k][t + 1:].shape) * (1e9 if k == "medto" else 1.0)
    pert = C.factor_panel(d2).dropna(how="all")
    a, b = base.iloc[: t + 1], pert.iloc[: t + 1]
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)
    assert not np.allclose(base.iloc[t + 1:].to_numpy(), pert.iloc[t + 1:].to_numpy(), equal_nan=True)


def test_factor_signals_ignore_the_interval_that_ends_after_the_signal():
    """Row t's signals (60d vol, 7d funding) must not use ret / fund of row t-1 (that interval ends after t's signal time)."""
    d = _grid()
    t = 100
    d2 = _copy(d)
    d2["f64"]["ret"][t - 1] *= 25.0
    d2["f64"]["fund"][t - 1] += 0.05
    a = C.factor_panel(d).dropna(how="all").iloc[t]
    b = C.factor_panel(d2).dropna(how="all").iloc[t]
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_vol_match_is_lagged_and_scale_free():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2023-01-01", periods=300, freq="D")
    r = pd.Series(rng.normal(0.001, 0.02, 300), index=idx)
    v, lev = C.vol_match(r)
    t = 200
    r2 = r.copy()
    r2.iloc[t:] *= 10.0
    v2, lev2 = C.vol_match(r2)
    assert np.allclose(lev.iloc[: t + 1].to_numpy(), lev2.iloc[: t + 1].to_numpy(), equal_nan=True)   # lev[t] ignores r[t]
    assert np.isnan(lev.iloc[: C.VOL_MIN]).all()
    v3, _ = C.vol_match(r * 50.0)                                                                       # native scale does not matter
    assert np.allclose(v.to_numpy(), v3.to_numpy(), equal_nan=True)
    realised = v.dropna().std() * np.sqrt(365)
    assert 0.07 < realised < 0.13


def test_ols_nw_recovers_betas_and_shares_sum_to_r2():
    rng = np.random.default_rng(5)
    X = rng.normal(0, 0.02, (3000, 3))
    y = 0.0002 + X @ np.array([0.5, -0.3, 0.0]) + rng.normal(0, 0.01, 3000)
    res = C.ols_nw(y, X, 10)
    assert abs(res["b"][1] - 0.5) < 0.03 and abs(res["b"][2] + 0.3) < 0.03 and abs(res["b"][3]) < 0.03
    assert abs(sum(res["share"]) - res["r2"]) < 1e-6
    assert res["t"][1] > 20


def test_dsr_deflates_with_trials():
    rng = np.random.default_rng(11)
    x = rng.normal(0.001, 0.02, 1500)
    p1, p100 = C.dsr(x, 1), C.dsr(x, 100)
    assert p1 is not None and p100 is not None and p100 < p1
    assert C.dsr(x, None) is None


def test_max_dd_and_under_water():
    mdd, longest, share = C.max_dd(np.array([1.0, 1.1, 0.99, 1.0, 1.2, 1.1]))
    assert abs(mdd - (0.99 / 1.1 - 1)) < 1e-12 and longest == 2 and abs(share - 3 / 6) < 1e-12
