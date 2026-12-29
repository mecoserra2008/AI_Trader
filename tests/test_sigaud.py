"""SIGAUD offline tests (no lake, no journal, no network): statistics, the shrink pool, QLIKE floor, realised |r|."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.sigaud import common as C
from ai_trader.research.sigaud import data as DA
from ai_trader.research.sigaud import stats as ST


def test_rankdata_ties_and_spearman():
    assert ST.rankdata(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]
    a = np.arange(20.0)
    assert ST.spearman(a, a ** 3) == pytest.approx(1.0)
    assert ST.spearman(a, -a) == pytest.approx(-1.0)
    assert ST.spearman(np.zeros(20), a) is None


def test_residualise_removes_controls():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = 1 + 2 * X[:, 0] - X[:, 1]
    assert np.max(np.abs(ST.residualise(y, X))) < 1e-9


def test_partial_spearman_rules():
    rng = np.random.default_rng(3)
    n = 300
    X1, X2, tr = rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=n)
    on = ST.partial_spearman(tr + 0.4 * rng.normal(size=n), X1, tr + 0.4 * rng.normal(size=n), X2, n_perm=500)
    off = ST.partial_spearman(rng.normal(size=n), X1, rng.normal(size=n), X2, n_perm=500)
    assert on["pass"] and not on["fail"] and on["rho"] > 0.5
    assert not off["pass"] and off["fail"]
    # the control is partialled out: a trait that is only the control does not persist beyond it
    c = rng.normal(size=n)
    Xa = np.column_stack([c, rng.normal(size=(n, 2))])
    only = ST.partial_spearman(c + 0.01 * rng.normal(size=n), Xa, c + 0.01 * rng.normal(size=n), Xa, n_perm=500)
    assert abs(only["rho"]) < 0.2


def test_fisher_bounds():
    f = ST.fisher(0.3, 400, 3, 0.2)
    assert f["lb95"] < 0.3 < f["ub95"]
    assert f["p_pos"] < 1e-6
    assert ST.fisher(0.0, 400, 3, 0.2)["p_lt"] < 0.001


def test_stationary_index_and_boot_ratio():
    rng = np.random.default_rng(0)
    ix = ST.stationary_index(50, 3, rng)
    assert len(ix) == 50 and ix.min() >= 0 and ix.max() < 50
    b = ST.boot_ratio(np.ones(30), np.full(30, 4.0), 3, n_boot=50)
    assert np.allclose(b, 0.25)


def test_share_rule_extremes():
    day = np.repeat(np.arange(25), 10)
    assert ST.share_rule(np.zeros(250), day)["fail"]
    r = ST.share_rule(np.ones(250), day)
    assert r["pass"] and not r["fail"]
    y = (np.arange(250) % 10 == 0).astype(float)      # exactly 10 %
    r = ST.share_rule(y, day)
    assert r["e"] == pytest.approx(0.10) and not r["pass"] and r["fail"]
    assert ST.share_rule(np.array([]), np.array([]))["n"] == 0


def test_mean_rule_signs():
    day = np.repeat(np.arange(40), 5)
    rng = np.random.default_rng(2)
    pos = ST.mean_rule(0.05 + 0.01 * rng.normal(size=200), day)
    neg = ST.mean_rule(-0.05 + 0.01 * rng.normal(size=200), day)
    assert pos["pass"] and not pos["fail"]
    assert neg["fail"] and not neg["pass"]


def test_two_part_holm_sidak():
    assert ST.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert ST.two_part(True, False, False, True)[2] == "contradicts"
    h = ST.holm({"a": 0.01, "b": 0.04})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04)
    assert ST.sidak(0.01, 1) == pytest.approx(0.01)


def test_christoffersen_independent_vs_clustered():
    rng = np.random.default_rng(5)
    iid = ST.christoffersen([(rng.random(2000) < 0.1).astype(int)])
    clus = ST.christoffersen([np.repeat((rng.random(200) < 0.1).astype(int), 10)])
    assert iid["p"] > 0.01
    assert clus["p"] < 1e-6


def test_qlike_floor_and_minimum():
    h = np.array([1e-4, 1e-4])
    q = DA.qlike(np.array([0.0, 0.99e-4]), h, h)
    assert np.all(np.isfinite(q))
    assert q[1] == pytest.approx(0.0, abs=1e-12)      # x = 1 at RV + 0.01 h = h


def test_bucket_of():
    assert DA.bucket_of(np.array([0.0, 29.9, 30.0, 90.0, 179.9, 180.0, -1.0])).tolist() == [0, 0, 1, 2, 2, -1, -1]


def _synthetic_daily():
    rows = []
    t0 = C.ms(2026, 8, 1)
    for k in range(8):                                   # 8 young coins in bucket (30, 90), one day
        rows.append({"sym": f"C{k}", "t": t0, "s1": 0.01 * (k + 1), "full": k != 7, "rv": 0.002, "qv": 1.0, "n_h": 168 * k,
                     "age_d": 40.0, "first_ms": t0 - 40 * C.DAY})
    rows.append({"sym": "OLD", "t": t0, "s1": 0.5, "full": True, "rv": 0.002, "qv": 1.0, "n_h": 9999, "age_d": 400.0, "first_ms": 0})
    return pl.DataFrame(rows)


def test_young_panel_pool_and_shrink():
    Y = DA.young_panel(_synthetic_daily())
    assert "OLD" not in Y["sym"].to_list()               # older than 180 d: not in the panel, not in the pool
    assert "C7" not in Y["sym"].to_list()                # no full window: not evaluated ...
    c0 = Y.filter(pl.col("sym") == "C0").row(0, named=True)
    others = [0.5 * math.log(24 * (0.01 * (k + 1)) ** 2) for k in range(1, 8)]   # ... but C7 is in the pool (known at t)
    assert c0["lpool"] == pytest.approx(float(np.median(others)))
    assert c0["w"] == 0.0 and c0["h_shrunk"] == pytest.approx(math.exp(2 * c0["lpool"]))
    c1 = Y.filter(pl.col("sym") == "C1").row(0, named=True)
    assert c1["w"] == pytest.approx(0.5)


def test_realised_window_and_end():
    S = C.XS_END - 4 * C.H1
    T = pl.DataFrame({"sym": ["X", "X"], "S": [S, S + C.H1], "close_ref": [100.0, 100.0]})
    cl = {"X": {S + C.H1: 101.0, S + 4 * C.H1: 99.0, S + 2 * C.H1: 100.0}}
    R = DA.realised(T, cl)
    assert R["r1"][0] == pytest.approx(100 * math.log(1.01))
    assert R["r4"][0] == pytest.approx(100 * abs(math.log(0.99)))
    assert math.isnan(R["r4"][1])                        # ends after XS_END


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
