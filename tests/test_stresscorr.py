"""Offline tests for STRESSCORR (src/ai_trader/research/stresscorr): transforms, rules, the mean test, the guarded writer
and the per-origin / per-half builders on synthetic panels. No lake, no panel files."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.stresscorr import common as C
from ai_trader.research.stresscorr import data as D


def test_u_transform_and_fr_identity():
    # population: constant beta, BTC variance inflated by k in stress, idiosyncratic variance unchanged
    beta, sb, se, k = 0.8, 1.0, 1.2, 6.0
    a = beta * sb / math.sqrt(beta ** 2 * sb ** 2 + se ** 2)
    s = beta * sb * math.sqrt(k) / math.sqrt(beta ** 2 * sb ** 2 * k + se ** 2)
    ua, us = C.u_tr(np.array([a]))[0], C.u_tr(np.array([s]))[0]
    assert us == pytest.approx(ua + 0.5 * math.log(k), abs=1e-12)
    # the Forbes-Rigobon adjustment undoes the inflation exactly
    assert C.fr_adjust(np.array([s]), np.array([k]))[0] == pytest.approx(a, abs=1e-12)
    u = C.u_tr(np.array([-0.5, 0.0, 0.01, 0.02, 0.5, np.nan, 1.0]))
    assert np.isnan(u[[0, 1, 2, 3, 5, 6]]).all() and np.isfinite(u[4])


def test_two_part_and_trait_rule():
    assert C.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts")
    t = {"rho": 0.3, "boot": {"p_le_bar": 0.01, "p95": 0.4}, "fisher_contra": {"ub95": 0.4}, "fisher_lb": {"p_le_bar": 0.001}}
    assert C.trait_rule(t)["pass"] and not C.trait_rule(t)["fail"]
    t = {"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.05}, "fisher_contra": {"ub95": 0.08}, "fisher_lb": {"p_le_bar": 0.9}}
    assert C.trait_rule(t)["fail"] and not C.trait_rule(t)["pass"]
    assert not C.trait_rule({"rho": None})["pass"]


def test_mean_test_and_blocks():
    rng = np.random.default_rng(1)
    r = C.mean_test(0.1 + 0.05 * rng.standard_normal(40), reps=300)
    assert r["pass_mean"] and r["decisive_p"] < 0.05 and r["block"] == 8
    r = C.mean_test(-0.1 + 0.05 * rng.standard_normal(40), reps=300)
    assert r["contra"] and not r["pass_mean"]
    assert C.mean_test(np.array([0.1, 0.2]))["mean"] is None
    assert C.block_len(20) == 5 and C.block_len(100) == 8 and C.block_len(3) == 1
    ix = C.circ_block_index(10, 4, rng)
    assert len(ix) == 10 and ix.min() >= 0 and ix.max() < 10


def test_misclass_and_ratio_boot():
    assert C.misclass(np.array([0.8, 0.6]), np.array([0.9, 0.9])) == 0.5
    assert C.misclass(np.array([]), np.array([])) is None
    b = C.ratio_block_boot(np.full(30, 2.0), np.full(30, 8.0), reps=20)
    assert np.allclose(b, 0.25)
    assert C.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert C.sidak(0.01, 1) == pytest.approx(0.01)


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")


def _panel(T: int = 3000, n: int = 30, seed: int = 3) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    rb = 0.004 * rng.standard_t(3, T)
    beta = rng.uniform(0.3, 1.5, n)
    R = np.column_stack([rb] + [beta[j] * rb + 0.004 * rng.standard_normal(T) for j in range(n)])
    R[0] = np.nan
    syms = [C.BTC] + [f"C{j:02d}USDT" for j in range(n)]
    t0 = C.ms(2025, 1, 6)  # a Monday
    ts = np.arange(t0, t0 + T * C.H1, C.H1, dtype=np.int64)
    first = np.array([int(np.argmax(np.isfinite(R[:, j]))) for j in range(n + 1)])
    st = np.abs(rb) >= np.quantile(np.abs(rb), 0.9)
    return {"venue": "syn", "symbols": syms, "ts": ts, "R": R, "QV": np.ones_like(R, dtype=np.float32), "first": first}, st


def test_osa_rows_target_switch():
    P, st = _panel()
    lo, hi = int(P["ts"][2160]), int(P["ts"][-721])
    r0 = D.osa_rows(P, st, lo, hi, set(P["symbols"][1:]), with_target=False)
    r1 = D.osa_rows(P, st, lo, hi, set(P["symbols"][1:]), with_target=True)
    assert r0.height == r1.height > 0
    assert r0["Y"].is_nan().all() and not r1["Y"].is_nan().any()
    assert (r0["nY"] == r1["nY"]).all() and (r0["L"] == r1["L"]).all()
    # every origin is a Monday 00:00 UTC
    assert all(((o // C.DAY) + 3) % 7 == 0 and o % C.DAY == 0 for o in r1["origin"].unique().to_list())


def test_trt_units_target_switch():
    P, st = _panel()
    h = ((int(P["ts"][0]), int(P["ts"][1500])), (int(P["ts"][1500]), int(P["ts"][-1]) + C.H1))
    u0 = D.trt_units(P, st, h, 1000, set(P["symbols"][1:]), {}, with_target=False)
    u1 = D.trt_units(P, st, h, 1000, set(P["symbols"][1:]), {}, with_target=True)
    assert "s" not in u0.columns and "s" in u1.columns
    assert u1.height == 30 and u1["bars_ok"].all() and (u1["nst"] >= 60).all()
    assert (u1["s"] > u1["a"]).mean() > 0.9   # Forbes-Rigobon: stress hours raise the correlation mechanically


def test_valid_bars_filler_runs():
    import polars as pl

    t = np.arange(10, dtype=np.int64) * C.H1
    c = np.array([1.0, 1, 1, 1, 2, 2, 3, 3, 3, -1])
    qv = np.array([5.0, 0, 0, 0, 5, 0, 5, 0, 0, 5])
    df = pl.DataFrame({"ts": t, "open": c, "high": c, "low": c, "close": c, "qv": qv})
    v = D.valid_bars(df)
    assert v.tolist() == [True, False, False, False, True, True, True, True, True, False]


def test_run_segments_on_synthetic():
    from ai_trader.research.stresscorr import run as RN

    P, st = _panel(T=4000, n=40)
    crypto = set(P["symbols"][1:])
    lo, hi = int(P["ts"][2160]), int(P["ts"][-721])
    rows = D.osa_rows(P, st, lo, hi, crypto, with_target=True)
    r = RN.osa_segment(rows, 7, {s: ("a" if i % 2 else "b") for i, s in enumerate(sorted(crypto))})
    assert r["origins"] >= 5 and r["test"]["mean"] is not None and r["misclass_L"] is not None
    assert "sector_median_S_vs_L" in r["arms"] and "fr_adjusted_cut" in r["arms"]
    h = ((int(P["ts"][0]), int(P["ts"][2000])), (int(P["ts"][2000]), int(P["ts"][-1]) + C.H1))
    t = RN.trt_segment(P, st, crypto, h, 1000, {}, 11, {s: ("a" if i % 2 else "b") for i, s in enumerate(sorted(crypto))})
    assert t["primary"]["n"] == 40 and "pass" in t and "size" in t["arms"]
    # constant beta: the u-space partial must not show a spurious trait
    assert abs(t["primary"]["rho"]) < 0.5


def test_rep_segment_on_synthetic():
    import polars as pl

    from ai_trader.research.stresscorr import run as RN

    o = np.repeat(np.arange(30, dtype=np.int64) * 7 * C.DAY, 10)
    rng = np.random.default_rng(5)
    df = pl.DataFrame({"origin": o, "symbol": [f"S{i}" for i in range(10)] * 30, "btc_beta": [False] * 300, "unknown": [False] * 300,
                       "corr": rng.uniform(0.3, 0.6, 300), "stress_corr": rng.uniform(0.5, 0.95, 300), "btc_down_hours": [10] * 300,
                       "co_stops": [3] * 300})
    r = RN.rep_segment(df, 0, int(o.max()) + 1, 3)
    assert 0.0 < r["stat"]["share"] < 1.0 and r["boot"]["n_draws"] > 0 and r["decisive_p"] >= r["p_analytic"]
