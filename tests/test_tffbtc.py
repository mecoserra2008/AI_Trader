"""Offline tests for TFFBTC (pure functions; no data files read)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research.tffbtc import common as C
from ai_trader.research.tffbtc import data as D
from ai_trader.research.tffbtc import stats as S


def test_period_of():
    assert C.period_of("2018-04-10") == "P1"
    assert C.period_of("2021-01-05") == "P2"
    assert C.period_of("2024-06-25") == "P3"
    assert C.period_of("2026-06-30") == "P4"
    assert C.period_of("2026-07-07") == "HO"
    assert C.period_of("2027-01-05") is None


def test_slope_and_cbb_shapes():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    y = 0.5 * x + rng.standard_normal(200) * 0.1
    assert abs(S.slope(x, y) - 0.5) < 0.05
    idx = S.cbb_index(50, 6, 20, rng)
    assert idx.shape == (20, 50) and idx.min() >= 0 and idx.max() < 50
    # blocks are consecutive modulo n
    d = np.diff(idx[0][:6]) % 50
    assert np.all(d == 1)


def test_cell_rule_and_lines():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(150)
    y = 0.6 * x + rng.standard_normal(150)
    c = S.cell(x, y, seed=3, B=500, lines={"pass": 1.9, "contra": -1.9})
    assert c["pass_bare"] and c["pass"] and not c["contra"]
    c2 = S.cell(x, -y, seed=3, B=500, lines={"pass": 1.9, "contra": -1.9})
    assert c2["contra"] and not c2["pass"]


def test_aaft_keeps_marginal():
    rng = np.random.default_rng(2)
    x = rng.standard_t(3, 128)
    s = S.aaft(x, rng)
    assert np.allclose(np.sort(s), np.sort(x))
    assert not np.allclose(s, x)


def test_nw_ols_matches_ols_coefficients():
    rng = np.random.default_rng(4)
    X = np.column_stack([np.ones(100), rng.standard_normal(100)])
    y = X @ np.array([1.0, 2.0]) + rng.standard_normal(100)
    b, se = S.nw_ols(X, y, 4)
    assert np.allclose(b, np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.all(se > 0)


def test_trailing_sd_is_backward_only():
    x = np.arange(40, dtype=float)
    sd = D.trailing_sd(x, 26, 8)
    assert np.isnan(sd[:8]).all()
    assert np.isclose(sd[8], np.std(x[:8], ddof=1))
    x2 = x.copy()
    x2[30] = 1e6                                    # a future value cannot change earlier sds
    assert np.allclose(D.trailing_sd(x2, 26, 8)[:31], sd[:31], equal_nan=True)


def test_is_verdict_rule():
    ok = {"b": 0.2, "n": 300, "pass": True, "contra": False}
    per_ok = {"b": 0.1, "n": 60, "pass": False, "contra": False}
    per_bad = {"b": -0.3, "n": 60, "pass": False, "contra": True}
    cells = {"pooled": ok, "P1": per_ok, "P2": per_ok, "P3": per_ok, "P4": per_ok}
    assert S.is_verdict(cells) == "supports"
    cells["P3"] = per_bad
    assert S.is_verdict(cells) == "inconclusive"
    cells = {"pooled": {"b": -0.2, "n": 300, "pass": False, "contra": True}, **{k: per_ok for k in C.PERIODS}}
    assert S.is_verdict(cells) == "contradicts"


def test_cotr_vars_side_switch():
    P = pd.DataFrame({"s": [1.0, -1.0], "c": [1.0, 2.0], "f": [0.001, 0.001], "fdn": [0.02, 0.02], "fup": [0.01, 0.01],
                      "pdn": [0.03, 0.03], "pup": [0.04, 0.04], "x_rv7": [0.0, 0.0], "x_rv84": [0.0, 0.0]})
    v = S.cotr_vars(P)
    assert np.isclose(v["y"][0], np.log(0.021)) and np.isclose(v["y"][1], np.log(0.011))
    assert np.isclose(v["X"][0, 2], np.log(0.031)) and np.isclose(v["X"][1, 2], np.log(0.041))


def test_ewma_var():
    r = np.array([0.01] * 25 + [np.nan, 0.02])
    v = D.ewma_var(r, 0.97, 20)
    assert np.isnan(v[18]) and np.isclose(v[19], 1e-4)
    assert np.isclose(v[-1], 0.97 * 1e-4 + 0.03 * 4e-4)


def test_release_rule_is_after_report():
    from ai_trader.research import cotx_data as X

    rel, _ = X.release_date(date(2024, 3, 5))
    assert rel == date(2024, 3, 8)
    rel2, _ = X.release_date(date(2026, 12, 16))
    assert rel2 > date(2026, 12, 16)
