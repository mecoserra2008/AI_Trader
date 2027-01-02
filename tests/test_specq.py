"""SPECQ offline tests (no data read): VR at entry, ratio bars, the pair trade's net R, the overlay's turn rule, the side-stratified
CR1 statistic and its worlds, and the verdict rule."""

from __future__ import annotations

import numpy as np

from ai_trader.research.specq import common as C


def test_vr_at_needs_contiguous_window_ending_at_entry():
    rng = np.random.default_rng(1)
    n = 200
    ts = np.arange(n, dtype=np.int64) * C.H1
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    t_entry = int(ts[180] + C.H1)                              # the bar opening at ts[180] closes at the entry
    v = C.vr_at(ts, c, t_entry)
    ref = C.variance_ratio(np.diff(np.log(c[180 - 168:181])))
    assert np.isclose(v, ref)
    assert np.isnan(C.vr_at(ts, c, int(ts[100] + C.H1)))       # fewer than 168 returns before
    ts2 = ts.copy()
    ts2[150:] += C.H1                                          # a missing hour inside the window
    assert np.isnan(C.vr_at(ts2, c, int(ts2[180] + C.H1)))


def test_vr_group_cuts():
    g = C.vr_group(np.array([1.3, 1.2, 1.1, 0.99, np.nan]))
    assert list(g) == [1, -1, -1, 0, -1]


def test_ratio_bars_open_is_previous_close_and_extremes():
    pa = {"ts": np.array([0, 1, 2, 4]) * C.H1, "o": np.array([10.0, 11, 12, 13]), "h": np.array([11.0, 12, 13, 14]), "l": np.array([9.0, 10, 11, 12]),
          "c": np.array([11.0, 12, 13, 14])}
    pb = {"ts": np.array([0, 1, 2, 3, 4]) * C.H1, "o": np.ones(5) * 2, "h": np.ones(5) * 2.2, "l": np.ones(5) * 1.8, "c": np.ones(5) * 2}
    r = C.ratio_bars(pa, pb)
    assert list(r["ts"]) == list(pa["ts"])
    assert np.allclose(r["c"], pa["c"] / 2)
    assert np.isclose(r["o"][1], r["c"][0]) and np.isclose(r["o"][3], 13 / 2)     # gap before ts 4h -> ratio of opens
    assert np.all(r["h"] >= np.maximum(r["o"], r["c"])) and np.all(r["l"] <= np.minimum(r["o"], r["c"]))
    x = C.ratio_bars(pa, pb, "extreme")
    assert np.isclose(x["h"][0], 11 / 1.8) and np.isclose(x["l"][0], 9 / 2.2)


def test_basket_index_leave_one_out_and_eligibility():
    nh = 40 * 24
    syms = ["BTCUSDT", "A", "B", "C", "D", "E", "F"]
    R = np.full((nh, len(syms)), 0.001)
    first = {s: 0 for s in syms}
    first["F"] = 20 * C.DAY                                    # F joins the basket only from day 50 (same returns)
    R[:, syms.index("A")] = 0.5                                # the coin itself never enters its own basket
    B = C.basket_index(R, syms, first, "A", t0=0, min_coins=4)
    assert np.isclose(B[-1], 0.001 * (nh - 30 * 24))               # constituents count only 30 days after their first bar
    assert np.isclose(B[30 * 24 - 1], 0.0)


def test_pair_r_costless_matches_ratio_return_times_btc_move():
    z = {"maker": 0.0, "taker": 0.0, "slip": 0.0, "peg_slip": 0.0}
    r = C.pair_r(1, 1.0, 0.9, 1.1, 100.0, 100.0, z)
    assert np.isclose(r, 1.0)                                  # +10 % ratio move with a 10 % stop = +1 R
    r2 = C.pair_r(-1, 1.0, 1.1, 0.9, 100.0, 110.0, z)
    assert np.isclose(r2, (1.1 - 0.9 * 1.1) / 0.1)
    c = {"maker": 2.0, "taker": 5.5, "slip": 1.0, "peg_slip": 1.0}
    assert C.pair_r(1, 1.0, 0.9, 1.0, 100.0, 100.0, c) < 0    # flat ratio pays both legs' costs


def test_first_turn_crossing_vs_state():
    cm = np.arange(10, dtype=np.int64) * C.H4
    sr = np.array([0.5, 0.4, -0.1, -0.2, 0.3, -0.4, 0.2, 0.1, 0.1, 0.1])
    assert C.first_turn(cm, sr, 1, int(cm[0]), int(cm[9])) == 2
    assert C.first_turn(cm, sr, 1, int(cm[2]), int(cm[9])) == 5          # already against at entry: waits for the next turn
    assert C.first_turn(cm, sr, 1, int(cm[2]), int(cm[9]), state=True) == 3
    assert C.first_turn(cm, sr, -1, int(cm[0]), int(cm[9])) == 4
    assert C.first_turn(cm, sr, 1, int(cm[0]), int(cm[2])) is None        # the turn at the own exit close does not count


def test_strat_stat_pooled_matches_two_group_difference_and_stratification():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.normal(size=n)
    grp = rng.integers(0, 2, n)
    side = np.where(rng.random(n) < 0.5, -1, 1)
    blk = rng.integers(0, 20, n)
    p = C.strat_cell(y, grp, side, blk, pooled=True)
    assert np.isclose(p["D"], y[grp == 1].mean() - y[grp == 0].mean())
    from ai_trader.research.sideh import common as SH

    d = SH.diff2(y, grp == 1, grp == 0, blk)
    assert np.isclose(p["se"], d["se"]) and np.isclose(p["t"], d["t"])
    # a pure side effect with side mix differing by group: pooled D is biased, the stratified D is not
    y2 = np.where(side == 1, 1.0, -1.0) + 0 * y
    grp2 = np.where(side == 1, (rng.random(n) < 0.8).astype(int), (rng.random(n) < 0.2).astype(int))
    assert abs(C.strat_cell(y2, grp2, side, blk)["D"]) < 1e-12
    assert C.strat_cell(y2, grp2, side, blk, pooled=True)["D"] > 0.5


def test_strat_blockboot_centred_and_planted():
    rng = np.random.default_rng(4)
    n = 600
    y = rng.standard_t(3, n)
    grp = rng.integers(0, 2, n)
    side = np.where(rng.random(n) < 0.5, -1, 1)
    blk = rng.integers(0, 30, n)
    yc = C.centre_cells(y, grp, side)
    W = C.strat_blockboot(yc, grp, side, blk, rng, 2000)
    assert abs(np.nanmedian(W["t"])) < 0.15
    Wp = C.strat_blockboot(yc, grp, side, blk, rng, 500, delta=1.0)
    assert np.nanmedian(Wp["D"]) > 0.8


def test_flip1_symmetric():
    rng = np.random.default_rng(5)
    y = rng.normal(0.3, 1, 300)
    blk = rng.integers(0, 25, 300)
    W = C.flip1(y, blk, rng, 4000)
    assert abs(np.nanmedian(W["t"])) < 0.1


def test_verdicts_pos_rules():
    base = {"D": 0.3, "t": 3.0, "hi": 2.0, "lo": -2.0}
    cells = {"IS": base, "E1": {**base, "t": 0.0}, "E2": base, "E3": base, "HO": {"D": 0.1, "t": 1.0, "hi": 3.0, "lo": -3.0}}
    assert C.verdicts_pos(cells, True) == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}
    cells["E1"] = {**base, "t": -2.5}
    assert C.verdicts_pos(cells, True)["llm_in_sample"] == "inconclusive"
    assert C.verdicts_pos(cells, False)["llm_in_sample"] == "supports"
    cells["IS"] = {**base, "D": -0.3, "t": -2.5}
    assert C.verdicts_pos(cells, True)["llm_in_sample"] == "contradicts"
