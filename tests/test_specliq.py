"""SPECLIQ offline tests (no data read): features, the two-group CR1 difference, null-family mechanics, readings."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.specliq import common as C


def test_tercile_table_known_before_day_and_validity():
    Q = np.array([[1.0] * 40, [2.0] * 40, [3.0] * 40, [5.0] * 40])
    first = np.array([0, 0, 0, 10])
    last = np.array([39, 39, 39, 39])
    lab, T = C.tercile_table(Q, first, last, win=5)
    assert (lab[:, :5] == -1).all()
    assert list(lab[:3, 5]) == [0, 1, 2] and lab[3, 5] == -1           # coin 3 not valid until day 15
    assert T[0, 5] == 5.0                                              # days 0..4 only (known before day 5)
    assert list(lab[:, 20]) == [0, 0, 1, 2]


def test_fill_labels():
    lab = np.array([[-1, 1, -1, 2, -1]], np.int8)
    assert list(C.fill_labels(lab)[0]) == [1, 1, 1, 2, 2]


def test_basket_level_and_hedged_r():
    R = np.array([[0.1, 0.1], [0.0, np.nan], [-0.2, -0.2]])
    cum = C.basket_cum(R, min_coins=1)
    assert np.allclose(cum, [0.1, 0.1, -0.1])
    t0 = 0
    assert np.allclose(C.level_at(cum, t0, np.array([0, C.H1, 3 * C.H1])), [0.0, 0.1, -0.1])
    h = C.hedged_r(np.array([1.0]), np.array([-1.0]), np.array([100.0]), np.array([110.0]), np.array([-0.05]))
    assert np.isclose(h[0], 1.0 - 0.5)                                  # short: the basket's fall (0.05 / 0.10 R) removed


def test_gross_r_inverts_net_r():
    from ai_trader.agent.trend_sleeves import net_r

    costs = {"maker": 2.0, "taker": 5.5, "slip": 3.0, "peg_slip": 1.0}
    for side, e, s, x in ((1, 100.0, 95.0, 112.0), (-1, 50.0, 53.0, 47.0), (1, 10.0, 9.0, 9.0)):
        nr = net_r(side, e, s, x, costs=costs)
        g = C.gross_r(np.array([nr]), np.array([float(side)]), np.array([e]), np.array([s]), costs)
        assert np.isclose(g[0], side * (x - e) / abs(e - s))


def test_wdiff_matches_bybook_diff_stat():
    from ai_trader.research.bybook import common as BB

    rng = np.random.default_rng(1)
    n = 400
    y = rng.standard_t(3, n)
    blk = rng.integers(0, 8, n)
    f = rng.random(n) < 0.4
    a = ~f & (rng.random(n) < 0.6)
    st = BB.diff_stat(y, f, a, blk)
    B, _ = C.onehot(blk)
    D, se, t = C.wdiff(y, f[None], a[None], None, B)
    assert np.isclose(D[0], st["D"]) and np.isclose(se[0], st["se"])
    W = np.ones((1, n))
    D2, se2, _ = C.wdiff(y, f[None], a[None], W, B)
    assert np.isclose(D2[0], D[0]) and np.isclose(se2[0], se[0])


def test_perm_within_keeps_block_composition():
    rng = np.random.default_rng(2)
    lab = rng.integers(0, 3, 300)
    blk = rng.integers(0, 5, 300)
    p = C.perm_within(lab, blk, rng)
    for g in range(5):
        assert sorted(lab[blk == g]) == sorted(p[blk == g])


def test_shift_labels_draws_from_target_day():
    rng = np.random.default_rng(3)
    day = np.array([0, 0, 1, 1, 3])
    lab = np.array([0, 0, 2, 2, 1])
    out = C.shift_labels(lab, day, 4, 1, rng)                         # day 0 -> day 1 (2s); day 1 -> day 2 (none) -> day 3 (1); day 3 -> day 0 (0s)
    assert list(out) == [2, 2, 1, 1, 0]


def test_boot_weights_and_centred():
    rng = np.random.default_rng(4)
    w = C.boot_weights(np.array([0, 0, 1, 2]), rng, 50)
    assert w.shape == (50, 4) and (w[:, 0] == w[:, 1]).all() and np.allclose(w[:, [0, 2, 3]].sum(1), 3)
    y = np.array([1.0, 3.0, 10.0, 20.0, 5.0])
    f = np.array([True, True, False, False, False])
    a = np.array([False, False, True, True, False])
    c = C.centred(y, f, a)
    assert np.allclose(c, [-1, 1, -5, 5, 0])


def test_t_worlds_centred_families_and_lines():
    rng = np.random.default_rng(5)
    n = 600
    y = rng.standard_t(3, n)
    lab = rng.integers(0, 3, n)
    blk = np.arange(n) // 60
    day = np.arange(n) // 6
    coin = rng.integers(0, 40, n)
    tn = {}
    for fam in ("perm30", "dayshift", "coinboot+", "dayboot-"):
        r = C.t_worlds(fam, y, lab, 2, 0, blk, blk, day, coin, int(day.max() + 1), rng, 120)
        assert r["t"].shape == (120,)
        if fam == "perm30":
            assert abs(np.nanmean(r["D"])) < 1e-12
        tn[fam] = r["t"]
    thr = C.lines(tn)
    assert thr["hi"] > 0 > thr["lo"]
    c = C.t_cell(1.0, 0.1, thr, tn)
    assert c["pass"] and not c["contra"] and c["p_hi"] == pytest.approx(1 / 121)


def test_seg_verdicts_and_power():
    assert C.seg_verdicts({"IS": {"pass": True}, "HO": {"pass": False}}) == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}
    assert C.seg_verdicts({"IS": {"pass": False, "contra": True}, "HO": {"pass": True}}) == {"llm_in_sample": "contradicts", "clean_holdout": "inconclusive"}
    nul = {"D": np.zeros(10), "se": np.ones(10)}
    assert C.power(nul, 1.0, 2.0) == 1.0 and C.power(nul, 1.0, 0.5) == 0.0


def test_book_t_and_days():
    dd = np.r_[np.ones(30), -np.ones(30), np.ones(30)] * 0.1 + 0.05
    st = C.book_t(dd)
    assert np.isclose(st["D"], dd.mean()) and st["G"] == 3


def test_guard_refuses_outside_outputs(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")


def test_later_refuses_before_read_date():
    from ai_trader.research.specliq import later as L

    with pytest.raises(SystemExit):
        L.read(S={}, now_ms=L.READ_FROM - 1)
