"""CONVX offline tests (synthetic data only; no file reads)."""

from __future__ import annotations

from datetime import date

import numpy as np

from ai_trader.research.convx import common as C


def test_be_conventions():
    a = np.array([-1.0, 0.5, -1.0, 0.5, -100.0])
    b = np.array([4.0, 1.0, -1.0, -1.0, 1.0])
    v = C.be(a, b)
    assert np.isclose(v[0], 0.5)
    assert v[1] == 0.0 and v[2] == C.BE_CAP and v[3] == 0.0 and v[4] == C.BE_CAP


def test_fit_pair_recovers_break_evens():
    rng = np.random.default_rng(0)
    x = rng.standard_t(5, 4000)
    Pt = 0.5 * (x * x - 1.2 ** 2) + 0.1 * x + rng.normal(0, 0.05, len(x))
    Ps = 1.0 * (x * x - 0.9 ** 2) + rng.normal(0, 0.05, len(x))
    f = C.fit_pair(x[None], Pt[None], Ps[None])
    assert abs(f["be_t"][0] - 1.2) < 0.02 and abs(f["be_s"][0] - 0.9) < 0.02
    assert abs(f["delta"][0] - (0.9 - 1.2)) < 0.03


def test_ols_rows_matches_lstsq():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 50))
    y = rng.normal(size=(3, 50))
    X = C.design(x, True)
    co = C.ols_rows(y, X)
    for i in range(3):
        ref = np.linalg.lstsq(X[i], y[i], rcond=None)[0]
        assert np.allclose(co[i], ref)


def test_straddle_pnl_and_fees():
    # K = S0 = 100, premium 5 (2.5 each), settles at 110: payoff 10
    p0 = C.straddle_pnl(100.0, 2.5, 2.5, 100.0, 110.0, fees=False)
    assert np.isclose(p0, (10 - 5) / 5)
    p1 = C.straddle_pnl(100.0, 2.5, 2.5, 100.0, 110.0, fees=True)
    fee = 2 * min(3e-4 * 100, 0.125 * 2.5) + min(1.5e-4 * 110, 0.125 * 10)
    assert np.isclose(p1, (10 - 5 - fee) / 5)
    p2 = C.straddle_pnl(100.0, 2.5, 2.5, 100.0, 110.0, fees=False, half_spread=0.02)
    assert np.isclose(p2, (10 - 5 - 0.1) / 5)


def test_pick_straddle_nearest_with_both_legs():
    strike = np.array([90.0, 100.0, 100.0, 110.0, 110.0])
    cp = np.array(["C", "C", "C", "C", "P"])
    mark = np.array([0.1, 0.05, 0.06, 0.02, 0.1])
    idx = np.full(5, 101.0)
    ts = np.array([1, 2, 3, 4, 5])
    pk = C.pick_straddle(strike, cp, mark, idx, ts, 101.0)
    assert pk["K"] == 110.0                                 # 100 lacks a put
    assert np.isclose(pk["prem_c"], 0.02 * 101) and np.isclose(pk["prem_p"], 0.1 * 101)


def test_block_idx_and_shift():
    rng = np.random.default_rng(2)
    J = C.block_idx(20, 5, rng, L=8)
    assert J.shape == (5, 20) and J.min() >= 0 and J.max() < 20
    assert np.all((np.diff(J[:, :8], axis=1) % 20) == 1)
    s = C.shift_draws(100, 50, rng)
    assert s.min() >= 26 and s.max() <= 74


def test_verdict_rule():
    base = {e: {"delta": 0.5, "hi": 0.3, "lo": -0.3} for e in ("E1", "E2", "E3")}
    cells = {"IS": {"delta": 0.4, "hi": 0.2, "lo": -0.2}, **base, "HO": {"delta": 0.6, "hi": 0.5, "lo": -0.5}}
    assert C.verdict(cells) == {"llm_in_sample": "supports", "clean_holdout": "supports", "n_eras_above": 3, "convexity_precondition": True}
    cells["IS"] |= {"b_t": 0.01, "b_line": 0.02}
    assert C.verdict(cells)["llm_in_sample"] == "inconclusive"
    cells["IS"] |= {"b_t": 0.03}
    fam = {"boot": {"q05": -0.4, "q95": 0.3}, "plant": {"q05": -0.2, "q95": 0.5}, "shift": {"q05": -5.0, "q95": 0.0}}
    assert C.fixed_lines(fam) == {"hi": 0.5, "lo": -0.4}
    cells["E2"]["delta"] = cells["E3"]["delta"] = 0.1
    v = C.verdict(cells)
    assert v["llm_in_sample"] == "inconclusive" and v["clean_holdout"] == "inconclusive"
    cells["IS"]["delta"] = -0.5
    cells["HO"]["delta"] = -0.6
    v = C.verdict(cells)
    assert v["llm_in_sample"] == "contradicts" and v["clean_holdout"] == "contradicts"


def test_cells_and_weeks():
    assert C.cell_of(date(2021, 1, 8)) == "E1" and C.cell_of(date(2023, 1, 6)) == "E2"
    assert C.cell_of(date(2024, 7, 5)) == "E3" and C.cell_of(date(2026, 7, 3)) == "HO"
    assert C.cell_of(date(2026, 12, 4)) is None
    assert C.week_day0(date(2021, 1, 8)) == 7
    Fs = C.fridays(date(2021, 1, 8), date(2021, 2, 5))
    assert len(Fs) == 5 and all(F.weekday() == 4 for F in Fs)


def test_trade_weeks_sums_to_net():
    nh = int((C.BC.GRID_END - C.BC.GRID_START) // C.H1)
    cl = 100.0 * np.exp(np.cumsum(np.r_[0.0, np.random.default_rng(3).normal(0, 0.002, nh - 1)]))
    costs = {"maker": 1.0, "peg_slip": 0.5, "taker": 5.5, "slip": 2.0}
    e_ms = C.ms_of(date(2022, 3, 2), 13)
    x_ms = C.ms_of(date(2022, 3, 20), 5)
    w = C.trade_weeks(1, 100.0, 96.0, e_ms, x_ms, 1.234, cl, costs)
    assert np.isclose(w.sum(), 1.234)
    d = int((e_ms - C.SH - C.BC.BOOK_START) // C.DAY)
    assert np.all(w[:d] == 0)


def test_guard_refuses_option_history():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "options" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
