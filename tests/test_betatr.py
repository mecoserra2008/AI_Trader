"""Offline tests for BETATR's pure pieces (no data read)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.betatr import common as C

COSTS = {"maker": 2.0, "taker": 5.5, "slip": 2.0, "peg_slip": 1.3}


def test_basket_index_equal_growth_and_turnover():
    nh = 24 * 40
    R = np.full((nh, 7), 0.001)
    R[:, 0] = np.nan                                          # BTC column never used
    syms = ["BTCUSDT"] + [f"C{i}USDT" for i in range(6)]
    first = {s: C.GRID_START - 60 * C.DAY for s in syms}
    bi = C.basket_index(R, syms, first, C.GRID_START)
    assert np.allclose(np.diff(bi["lc"]), 0.001)              # every constituent grows alike -> index grows alike
    assert np.all(bi["n"] == 6)
    assert np.allclose(bi["turnover"][1:], 0.0)               # equal growth -> no drift -> no rebalancing


def test_basket_index_membership_and_min_coins():
    nh = 24 * 10
    R = np.zeros((nh, 6))
    syms = ["BTCUSDT"] + [f"C{i}USDT" for i in range(5)]
    first = {s: C.GRID_START - 60 * C.DAY for s in syms}
    first["C4USDT"] = C.GRID_START + 5 * C.DAY - 30 * C.DAY + C.DAY   # eligible from day 6 only
    bi = C.basket_index(R, syms, first, C.GRID_START)
    assert bi["n"][0] == 0 and bi["n"][24 * 6] == 5            # 4 constituents (< 5) -> flat; 5 from day 6
    assert np.allclose(bi["lc"], 0.0)


def test_basket_index_drift_turnover():
    nh = 48
    syms = ["BTCUSDT"] + [f"C{i}USDT" for i in range(5)]
    R = np.zeros((nh, 6))
    R[:24, 1] = np.log(2.0) / 24                               # one constituent doubles on day 0
    first = {s: C.GRID_START - 60 * C.DAY for s in syms}
    bi = C.basket_index(R, syms, first, C.GRID_START)
    assert np.isclose(bi["lc"][23], np.log(6 / 5))
    w = np.array([2, 1, 1, 1, 1]) / 6
    assert np.isclose(bi["turnover"][1], 0.5 * np.abs(w - 0.2).sum())


def test_index_bars_hl():
    lc = np.log(np.array([1.0, 1.1, 1.05, 1.2]))
    b = C.index_bars(lc)
    assert np.all(b["h"] >= np.maximum(b["o"], b["c"])) and np.all(b["l"] <= np.minimum(b["o"], b["c"]))
    b2 = C.index_bars(lc, lh=lc + 0.05, ll=lc - 0.05)
    assert np.all(b2["h"] > b["h"] - 1e-12) and np.all(b2["l"] < b["l"] + 1e-12)


def test_trade_daily_sums_to_net_r_and_days():
    from ai_trader.agent.trend_sleeves import net_r

    nh = int((C.DAY_END - C.GRID_START) // C.H1) + 24
    cl = 100 * np.exp(np.cumsum(np.full(nh, 0.0005)))
    e_ms = C.BOOK_START + 3 * C.DAY + 4 * C.H1
    x_ms = e_ms + 5 * C.DAY + 8 * C.H1
    entry = float(C.close_at(cl, np.asarray([e_ms]))[0])
    stop = entry * 0.95
    x = float(C.close_at(cl, np.asarray([x_ms]))[0])
    nr = net_r(1, entry, stop, x, costs=COSTS)
    d = C.trade_daily(1, entry, stop, e_ms, x_ms, nr, cl, COSTS)
    assert np.isclose(d.sum(), nr)
    nz = np.flatnonzero(d)
    assert nz[0] == 3 and nz[-1] == 8
    # open trade: marked to the grid end, no exit cost
    d2 = C.trade_daily(1, entry, stop, e_ms, C.INF, np.nan, cl, COSTS)
    assert np.isfinite(d2).all() and d2[-1] != 0


def test_trade_daily_rebal_cost_reduces():
    nh = int((C.DAY_END - C.GRID_START) // C.H1) + 24
    cl = np.full(nh, 100.0)
    e_ms = C.BOOK_START + 2 * C.DAY
    x_ms = e_ms + 4 * C.DAY
    reb = np.full(int(nh / 24) + 2, 0.01)
    a = C.trade_daily(1, 100.0, 95.0, e_ms, x_ms, -0.01, cl, COSTS)
    b = C.trade_daily(1, 100.0, 95.0, e_ms, x_ms, -0.01, cl, COSTS, rebal=reb)
    assert b.sum() < a.sum()


def test_corr_sharpe_rows():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    y = 0.6 * x + 0.8 * rng.standard_normal(5000)
    assert abs(C.corr_rows(x, y)[0] - 0.6) < 0.03
    assert np.isclose(C.sharpe_rows(np.r_[1.0, 2.0, 3.0])[0], 2.0 / 1.0 * np.sqrt(365))


def test_stat_boot_idx_and_shifts():
    rng = np.random.default_rng(1)
    idx = C.stat_boot_idx(200, 50, rng, 20)
    assert idx.shape == (50, 200) and idx.min() >= 0 and idx.max() < 200
    run = np.mean(np.diff(idx, axis=1) % 200 == 1)
    assert 0.9 < run < 0.99
    s = C.shifts(730, 100, rng)
    assert s.min() >= 90 and s.max() <= 640
    wb = C.whole_block_idx(95, 3, rng, 30)
    assert all(len(w) >= 95 - 30 for w in wb)


def test_alpha_rows_and_hac():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(1000)
    y = 0.1 + 0.5 * x + 0.1 * rng.standard_normal(1000)
    a, b = C.alpha_rows(y, x)
    assert abs(a[0] - 0.1) < 0.02 and abs(b[0] - 0.5) < 0.02
    a2, b2, t = C.hac_t_alpha(y, x)
    assert np.isclose(a2, a[0]) and t > 10
    assert np.isnan(C.hac_t_alpha(y, np.zeros(1000))[2])


def _rule():
    r = {e: {"corr_line": 0.5, "con_line": 0.3} for e in ("E1", "E2", "E3", "HO")}
    r["IS"] = {"r2_line": 0.01, "con_line": 0.3}
    return r


def test_span_verdicts():
    cells = {e: {"corr": 0.6, "r2": 0.36} for e in C.CELLS}
    assert C.span_verdicts(cells, _rule()) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    cells["E2"]["corr"] = 0.45
    assert C.span_verdicts(cells, _rule())["llm_in_sample"] == "inconclusive"
    cells = {e: {"corr": 0.2, "r2": 0.04} for e in C.CELLS}
    assert C.span_verdicts(cells, _rule()) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}
    cells = {e: {"corr": 0.6, "r2": 0.36} for e in C.CELLS}
    cells["HO"] = {"corr": 0.4, "r2": 0.16}
    assert C.span_verdicts(cells, _rule()) == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}


def test_ni_and_tail_verdicts():
    c = {"IS": {"dsr": 0.5, "q05": -0.5, "q95": 0.6}, "HO": {"dsr": 0.0, "q05": -1.0, "q95": 1.0}}
    assert C.ni_verdicts(c) == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}
    c["IS"]["dsr"] = -0.9
    assert C.ni_verdicts(c)["llm_in_sample"] == "contradicts"
    t = {"IS": {"dsr": 0.5, "lo": -0.3, "hi": 0.35}, "HO": {"dsr": -0.6, "lo": -0.5, "hi": 0.5}}
    assert C.tail_verdicts(t) == {"llm_in_sample": "supports", "clean_holdout": "contradicts"}


def test_guard_refuses(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
