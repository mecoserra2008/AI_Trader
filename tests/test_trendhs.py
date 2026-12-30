"""Offline tests for TRENDHS (no lake, no data files)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.trendhs import common as C
from ai_trader.research.trendhs import later as L


def test_sharpe_and_vov():
    x = np.r_[np.full(10, 0.01), np.full(10, -0.005)]
    assert np.isclose(C.sharpe(x), x.mean() / x.std(ddof=1) * np.sqrt(252))
    assert not np.isfinite(C.sharpe(np.zeros(50)))
    assert not np.isfinite(C.vov(np.ones(500)))                       # sd 0 in every block
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0, s, 21) for s in (0.01, 0.02) * 6])
    v = C.vov(r)
    assert np.isfinite(v) and v > 0.2
    assert not np.isfinite(C.vov(r[:21 * 7]))                          # fewer than 8 blocks


def test_market_rows_and_table():
    d = pd.bdate_range("2014-12-01", periods=60)
    N = np.zeros((60, 2))
    N[10:, 0] = 3.0                                                    # market A holds from row 10 (active from row 11)
    inst = np.zeros((60, 2))
    inst[11:, 0] = np.where(np.arange(49) % 2 == 0, 0.002, -0.001)
    hb = np.ones((60, 2), bool)
    hb[50:, 0] = False                                                 # last bar of A at row 49
    ret = np.random.default_rng(1).normal(0, 0.01, (60, 2))
    sig = np.full((60, 2), 5.0)
    t = C.table(d, ["A", "B"], inst, N, hb, ret, sig, np.ones((60, 2), bool), "2014-12-01", "2015-12-31")
    assert t["A"]["n"] == 39 and t["A"]["active"] == 39 and t["A"]["first"] == str(d[11].date()) and t["A"]["last"] == str(d[49].date())
    assert np.isclose(t["A"]["sharpe"], C.sharpe(inst[11:50, 0]))
    assert t["A"]["mean_abs_fc"] == 5.0
    assert t["B"]["n"] == 0 and t["B"]["sharpe"] is None               # never held
    t2 = C.table(d, ["A", "B"], inst, N, hb, ret, sig, np.ones((60, 2), bool), "2014-12-01", "2015-12-31", outcome=False)
    assert t2["A"]["sharpe"] is None and t2["A"]["active"] == 39


def test_eligible_rule():
    def row(a, s=0.1):
        return {"active": a, "sharpe": s, "vov": 0.3, "mean_abs_fc": 6.0}

    tabs = {"H1": {"X": row(504), "Y": row(503), "Z": row(900, None)}, "H2": {"X": row(600), "Y": row(900), "Z": row(900)}}
    assert C.eligible(tabs) == ["X"]
    assert C.eligible(tabs, outcome=False) == ["X", "Z"]


def test_dummies_and_partial():
    g = np.array(["b", "a", "a", "c"])
    D = C.dummies(g)
    assert D.shape == (4, 2) and D[:, 0].tolist() == [1, 0, 0, 0] and D[:, 1].tolist() == [0, 0, 0, 1]
    assert C.dummies(np.array(["a", "a"])).shape == (2, 0)
    rng = np.random.default_rng(2)
    n = 40
    X = rng.normal(size=(n, 2))
    s = rng.normal(size=n)
    assert abs(C.partial(s + 5 * X[:, 0], X, s + 5 * X[:, 0], X) - 1.0) < 1e-12
    assert not np.isfinite(C.partial(s[:8], X[:8], s[:8], X[:8]))


def test_halves_and_is_rule():
    rng = np.random.default_rng(3)
    n = 42
    g = np.repeat(np.array(["A", "B", "C", "D", "E", "F"]), 7)
    X = np.column_stack([C.dummies(g), rng.normal(size=n), rng.normal(size=n)])
    s = rng.normal(0.2, 0.3, n)
    t = C.halves_test(s, s + rng.normal(0, 0.02, n), X, X, g, reps=200, n_perm=500)
    r = C.is_rule(t)
    assert r["verdict"] == "supports" and r["lb90_rho"] > 0 and r["decisive_p"] < 0.05
    t2 = C.halves_test(s, -s, X, X, g, reps=200, n_perm=500)
    assert C.is_rule(t2)["verdict"] == "contradicts"
    t3 = C.halves_test(s[:15], s[:15], X[:15], X[:15], g[:15], reps=50, n_perm=50)
    assert C.is_rule(t3)["verdict"] == "inconclusive"                  # fewer than MIN_UNITS


def test_rank_test_rules():
    rng = np.random.default_rng(4)
    a = rng.normal(size=40)
    assert C.rank_test(a, a + rng.normal(0, 0.05, 40), reps=200, n_perm=500)["verdict"] == "supports"
    assert C.rank_test(a, -a, reps=200, n_perm=500)["verdict"] == "contradicts"
    assert C.rank_test(a[:10], a[:10])["verdict"] == "inconclusive"


def test_fisher_bounds():
    f = C.fisher(0.3, 42, 0, 0.3)
    assert abs(f["p_le_bar"] - 0.5) < 1e-9 and f["lb90"] < 0.3 < f["ub95"]
    assert C.fisher(float("nan"), 42, 0)["p_pos"] is None


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")


def test_later_refuses_before_read_date():
    with pytest.raises(SystemExit):
        L._gate(datetime(2027, 12, 31, tzinfo=UTC), allow_changed=False)


def test_later_pins_frozen():
    assert L.pins() == L.PINS
