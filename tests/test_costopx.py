"""COSTOPX offline tests (no data files): co-stop ratio arithmetic, the trailing window's point-in-time bounds, the block grid,
the forecast-error interval rule, the holdout cell, the trait rule, the verdict rule, the cap replay and the later read's date guard."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.costopx import common as C
from ai_trader.research.costopx import run as R


def _agg(n=200, ratio=0.8, seed=0):
    rng = np.random.default_rng(seed)
    o = C.ms(2021, 1, 4) + np.arange(n) * C.WEEK
    dn = rng.integers(200, 400, n).astype(float)
    db = rng.integers(200, 400, n).astype(float)
    cb = rng.binomial(db.astype(int), 0.5).astype(float)
    cn = rng.binomial(dn.astype(int), 0.5 * ratio).astype(float)
    return o, cn, dn, cb, db


def test_ratio_of_pooled_and_nan():
    assert C.ratio_of([1, 1], [4, 4], [2, 2], [4, 4]) == pytest.approx(0.5)
    assert math.isnan(C.ratio_of([1], [0], [1], [1]))
    assert math.isnan(C.ratio_of([1], [1], [0], [1]))


def test_trailing_uses_only_closed_windows():
    o, cn, dn, cb, db = _agg()
    t = int(o[100])
    r, n = C.trailing(o, cn, dn, cb, db, t, 52)
    m = (o <= t - C.W_OUT) & (o > t - C.W_OUT - 52 * C.WEEK)
    assert n == m.sum() == 52
    assert r == pytest.approx(C.ratio_of(cn[m], dn[m], cb[m], db[m]))
    assert (o[m] + C.W_OUT <= t).all()
    _, nx = C.trailing(o, cn, dn, cb, db, t, None)
    assert nx == int((o <= t - C.W_OUT).sum())


def test_blocks_start_after_warmup_and_tile():
    first = C.ms(2021, 4, 5)
    b = C.blocks(first, C.ms(2021, 4, 5), C.ms(2026, 5, 26))
    assert b[0][0] >= first + C.TRAIL_W + C.W_OUT
    assert all((s - C.GRID0) % C.BLOCK == 0 for s, _ in b)
    assert all(b[i][1] == b[i + 1][0] for i in range(len(b) - 1))
    assert b[-1][1] == C.ms(2026, 5, 26)


def test_band_interval_inside_and_outside():
    rng = np.random.default_rng(1)
    inside = C.band_interval(rng.normal(0.0, 0.05, 12), seed=1)
    assert inside["inside"] and not inside["outside"]
    above = C.band_interval(rng.normal(0.6, 0.05, 12), seed=1)
    assert above["outside"] and above["side"] == "above" and not above["inside"]
    few = C.band_interval(np.array([0.0, 0.1]), seed=1)
    assert not few["inside"] and not few["outside"]


def test_trail_cell_constant_world_mean_error_near_zero():
    o, cn, dn, cb, db = _agg(n=280, ratio=0.8, seed=3)
    blks = C.blocks(int(o.min()), int(o.min()), int(o.max()) + 1)
    r = C.trail_cell(o, cn, dn, cb, db, blks, seed=2)
    assert r["n_blocks"] >= 10
    assert abs(r["interval"]["mean"]) < 0.05


def test_ho_cell_interval_and_rule():
    o, cn, dn, cb, db = _agg(n=280, ratio=0.8, seed=4)
    lo, hi = int(o[260]), int(o[279]) + 1
    r = C.ho_cell(o, cn, dn, cb, db, lo, hi, seed=5, B=300)
    assert r["origins"] == 20
    assert r["ci90"][0] < r["e_trail"] < r["ci90"][1]
    assert r["contra"] is False


def test_trt_rule_and_std_verdict():
    t = {"rho": 0.4, "boot": {"p_le_bar": 0.05, "p95": 0.6}, "fisher_lb": {"p_le_bar": 0.04}, "fisher_contra": {"ub95": 0.6}}
    assert C.trt_rule(t)["pass"] and not C.trt_rule(t)["fail"]
    t2 = {"rho": 0.25, "boot": {"p_le_bar": 0.01, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.4}}
    assert not C.trt_rule(t2)["pass"]
    t3 = {"rho": -0.2, "boot": {"p_le_bar": 0.99, "p95": 0.05}, "fisher_lb": {"p_le_bar": 0.99}, "fisher_contra": {"ub95": 0.05}}
    assert C.trt_rule(t3)["fail"]
    assert C.std_verdict(True, False, True, False) == ("supports", "supports", "supports")
    assert C.std_verdict(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.std_verdict(False, True, False, False)[2] == "contradicts"


def test_cap_replay_blocks_in_stress_only():
    h = C.H1
    er = pl.DataFrame({"entry_ms": [0, h, 2 * h, 3 * h, 4 * h], "exit_ms": [100 * h] * 5, "side": [1, 1, 1, 1, 1], "R": [1.0] * 5})
    beta = np.array([True, True, False, False, False])
    calm = np.zeros(5, bool)
    stress = np.ones(5, bool)
    assert R.replay(er, beta, calm, 1.0).sum() == 5            # no stress: non-btc_beta coins are free, btc_beta cap not reached
    k = R.replay(er, beta, stress, 1.0)                         # one bet in stress: at most 3 open
    assert k.sum() == 3 and k[:3].all()
    k2 = R.replay(er, beta, stress, 0.5)                        # weight 0.5: 1 + 1 + 0.5 + 0.5 = 3, the fifth is blocked
    assert k2.sum() == 4 and not k2[4]


def test_later_refuses_before_read_date():
    from ai_trader.research.costopx import later as L

    with pytest.raises(SystemExit):
        L.read_l(now_ms=C.ms(2027, 7, 29))
    assert len(L.L_SET) == 22 and not set(L.L_SET) & {"PAXGUSDT", "XAUTUSDT"}
