"""SIDEH offline tests (no data read): the point-in-time basket pieces, hedged R, the one- and two-group CR1 statistics, the
whole-block bootstrap, verdict rules and the long-only sub-book mapping."""

from __future__ import annotations

import numpy as np

from ai_trader.research.sideh import common as C


def test_coin_returns_consecutive_burn_and_cap():
    t0 = 0
    ts = np.array([0, 1, 2, 4, 5, 6]) * C.H1
    c = np.array([100.0, 110.0, 121.0, 50.0, 55.0, 500.0])
    r = C.coin_returns(ts, c, t0, 8, burn=1, cap=1.0)
    assert np.isnan(r[1])                                   # first return burnt
    assert np.isclose(r[2], np.log(121 / 110))
    assert np.isnan(r[4])                                   # gap: bar 3 missing
    assert np.isclose(r[5], np.log(55 / 50))
    assert np.isnan(r[6])                                   # |log(500/55)| > 1 dropped


def test_window_matches_level_at_convention():
    h0, h1 = C.window(C.GRID_START + 4 * C.H1, C.GRID_START + 10 * C.H1)
    assert (h0, h1) == (4, 10)                              # bars opening at 4h .. 9h close in (entry, exit]


def test_basket_mean_min_coins_and_constituents_point_in_time():
    Rw = np.array([[0.1, 0.3, np.nan], [0.2, np.nan, np.nan]])
    assert np.allclose(C.basket_mean(Rw, min_coins=2), [0.2, 0.0])
    syms = ["BTCUSDT", "AAA", "BBB", "CCC"]
    first = {"BTCUSDT": 0, "AAA": 0, "BBB": 0, "CCC": 100 * C.DAY}
    cols = C.constituents(syms, first, "AAA", 110 * C.DAY)
    assert cols == [2]                                      # BTC, the traded coin and the coin listed < 30 days before are out
    assert C.constituents(syms, first, "AAA", 131 * C.DAY) == [2, 3]


def test_beta_before_uses_only_prior_hours():
    rng = np.random.default_rng(0)
    rb = rng.normal(0, 0.01, 2000)
    r = 1.5 * rb + rng.normal(0, 0.001, 2000)
    r[1000:] = -5 * rb[1000:]                               # after the entry: must not matter
    assert abs(C.beta_before(r, rb, 1000) - 1.5) < 0.05
    assert C.beta_before(r, rb, 100) == 1.0                  # fewer than 240 pairs


def test_hedged_r_sign():
    h = C.hedged_r(np.array([1.0, 1.0]), np.array([-1.0, 1.0]), np.array([100.0, 100.0]), np.array([110.0, 90.0]), np.array([-0.05, -0.05]))
    assert np.allclose(h, [0.5, 1.5])                        # short: basket fall removed; long: basket fall added back
    hb = C.hedged_r(np.array([1.0]), np.array([1.0]), np.array([100.0]), np.array([90.0]), np.array([0.05]), beta=2.0)
    assert np.isclose(hb[0], 0.0)


def test_mean1_and_diff2_cr1():
    from ai_trader.research.bybook import common as BB

    rng = np.random.default_rng(1)
    y = rng.standard_t(3, 300)
    blk = rng.integers(0, 10, 300)
    st = C.mean1(y, blk)
    _, inv = np.unique(blk, return_inverse=True)
    z = np.bincount(inv, weights=y) - y.mean() * np.bincount(inv)
    assert np.isclose(st["se"], np.sqrt(10 / 9 * (z @ z)) / 300)
    f = rng.random(300) < 0.5
    d = C.diff2(y, f, ~f, blk)
    ref = BB.diff_stat(y, f, ~f, blk)
    assert np.isclose(d["D"], ref["D"]) and np.isclose(d["se"], ref["se"])


def test_blockboot1_centred_world_is_centred():
    rng = np.random.default_rng(2)
    y = rng.standard_t(3, 500)
    blk = np.repeat(np.arange(25), 20)
    w = C.blockboot1(y - y.mean(), blk, rng, 2000)
    assert abs(np.nanmean(w["D"])) < 0.02 and np.nanpercentile(w["t"], 95) > 1.0


def test_block_of_unique_across_eras():
    e = np.array([C.ERAS["E1"][0], C.ERAS["E2"][0], C.ERAS["E2"][0] + 31 * C.DAY, C.ERAS["E1"][0] - C.DAY])
    b = C.block_of(e)
    assert list(b) == [1000 * 0, 1000 * 1, 1000 * 1 + 1, -1]


def test_verdict_rules():
    cell = {"hi": 2.0, "lo": -2.0}
    cells = {c: {**cell, "D": -0.5, "t": -1.0} for c in C.CELLS}
    cells["IS"] = {**cell, "D": -0.5, "t": -2.5}
    assert C.side_verdicts(cells)["llm_in_sample"] == "supports"
    cells["E2"] = {**cell, "D": 0.5, "t": 2.5}              # an era above its q95 blocks support
    assert C.side_verdicts(cells)["llm_in_sample"] == "inconclusive"
    cells["IS"] = {**cell, "D": 0.5, "t": 2.5}
    assert C.side_verdicts(cells)["llm_in_sample"] == "contradicts"
    r = {c: {**cell, "D": 0.1, "t": 0.5} for c in C.CELLS}
    r["IS"] = {**cell, "D": 0.2, "t": 2.5}
    assert C.resid_verdicts(r)["llm_in_sample"] == "supports"
    r["E1"] = {**cell, "D": -0.5, "t": -2.5}
    assert C.resid_verdicts(r)["llm_in_sample"] == "inconclusive"
    b = {c: {**cell, "D": 0.1, "t": 2.5} for c in C.CELLS}
    assert C.book_verdicts(b) == {"llm_in_sample": "supports", "clean_holdout": "supports"}


def test_lines_and_pvals():
    tn = {"a": np.linspace(-1, 1, 101), "b": np.linspace(-3, 3, 101)}
    L = C.lines(tn)
    assert np.isclose(L["hi"], 2.7) and np.isclose(L["lo"], -2.7)
    ph, pl = C.pvals(2.8, tn)
    assert np.isclose(ph, 5 / 102)
    assert pl == 1.0


def test_sub_book_maps_back_to_full_index():
    from ai_trader.research.sideh import premise as P

    cd = {"sym": ["A", "B", "C", "D"], "entry_ms": np.array([0, 1, 2, 3]) * C.H4, "exit_ms": np.array([10, 10, 10, 10]) * C.H4,
          "R": np.zeros(4), "side": np.array([1, -1, 1, 1])}
    bs = {"cd": cd, "oidx": np.zeros(4, np.int64), "table": [{s: frozenset() for s in "ABCD"}]}
    a = P.sub_book(bs, cd["side"] == 1, slots=2)
    assert list(a) == [True, False, True, False]
    assert list(P.sub_book(bs, np.ones(4, bool), slots=2)) == [True, True, False, False]
