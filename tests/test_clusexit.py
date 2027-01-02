"""Offline tests for CLUSEXIT (no data files read)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.clusexit import common as C

H1, H4, DAY = C.H1, C.H4, C.DAY


def test_ceil4_trigger_close():
    t0 = 1_000 * H4
    assert C.ceil4(np.asarray([t0]))[0] == t0
    assert C.ceil4(np.asarray([t0 + H1]))[0] == t0 + H4
    assert C.ceil4(np.asarray([t0 + 3 * H1]))[0] == t0 + H4


def test_stop_pairs_age_side_open_and_pit():
    base = 10_000 * H4
    sym = np.asarray(["A", "B", "C", "D", "E"], dtype=object)
    side = np.asarray([1, 1, -1, 1, 1])
    entry = np.asarray([base, base - 10 * H4, base - 10 * H4, base - H4, base - 10 * H4])
    # A stops at base + 2h (trigger base + 4h); B open (old), C opposite, D too young, E exits before the trigger close
    exit_ = np.asarray([base + 2 * H1, C.INF, C.INF, C.INF, base + 3 * H1])
    why = np.asarray(["stop", "open", "open", "open", "signal"], dtype=object)
    P = C.stop_pairs(sym, side, entry, exit_, why, 24, True)
    assert P["o"].tolist() == [1] and P["m"].tolist() == [0] and P["c"].tolist() == [base + H4]
    Po = C.stop_pairs(sym, side, entry, exit_, why, 24, False)
    assert Po["o"].tolist() == [2]
    Pv = C.stop_pairs(sym, side, entry, exit_, why, 0, True)
    assert sorted(Pv["o"].tolist()) == [1, 3]


def test_states_and_any_by():
    P = {"o": np.asarray([0, 0, 1]), "m": np.asarray([2, 3, 2]), "c": np.asarray([H4 * 5, H4 * 5, H4 * 5])}
    inv, so, sc = C.states_of(P)
    assert so.tolist() == [0, 1] and inv.tolist() == [0, 0, 1] and sc.tolist() == [H4 * 5, H4 * 5]
    assert C.any_by(inv, np.asarray([False, True, False]), 2).tolist() == [True, False]


def test_same_el_codes():
    T = np.asarray([[0, 0, 1, -1]])
    PC = {"qq": np.zeros(3, np.int64), "ok": np.ones(3, bool), "os": np.asarray([0, 0, 3]), "ms": np.asarray([1, 2, 0])}
    el, s = C.same_el(T, PC)
    assert el.tolist() == [True, True, False] and s.tolist() == [True, False, False]


def _bars(closes, t0, lows=None, highs=None):
    n = len(closes)
    c = np.asarray(closes, float)
    return {"ts": t0 + H1 * np.arange(n), "o": c.copy(), "h": c if highs is None else np.asarray(highs, float),
            "l": c if lows is None else np.asarray(lows, float), "c": c}


def test_r72_no_touch_and_touch_and_gap():
    t0 = 100 * DAY
    n = 100
    b = _bars([100.0] * 4 + [110.0] * (n - 4), t0)
    t = np.asarray([t0 + 4 * H1])                      # P_t = close of the bar ending at t (100)
    r, tx = C.r72(b, np.asarray([1]), np.asarray([100.0]), np.asarray([90.0]), t)
    assert np.isclose(r[0], np.log(110 / 100) / abs(np.log(90 / 100)))
    assert tx[0] == t[0] + 72 * H1
    lows = [100.0] * 10 + [85.0] + [100.0] * (n - 11)
    b2 = _bars([100.0] * n, t0, lows=lows)
    r2, tx2 = C.r72(b2, np.asarray([1]), np.asarray([100.0]), np.asarray([90.0]), t)
    assert np.isclose(r2[0], -1.0) and tx2[0] == t0 + 11 * H1
    b3 = _bars([100.0] * 10 + [80.0] + [100.0] * (n - 11), t0, lows=[100.0] * 10 + [80.0] + [100.0] * (n - 11))
    r3, _ = C.r72(b3, np.asarray([1]), np.asarray([100.0]), np.asarray([90.0]), t)
    assert np.isclose(r3[0], np.log(80 / 100) / abs(np.log(90 / 100)))
    short = _bars([100.0] * 20, t0)
    r4, _ = C.r72(short, np.asarray([1]), np.asarray([100.0]), np.asarray([90.0]), t)
    assert np.isnan(r4[0])


def test_net_r_vec_matches_formula():
    costs = {"maker": 2.0, "taker": 5.5, "slip": 3.0, "peg_slip": 1.0}
    from ai_trader.agent.trend_sleeves import net_r

    for sd, e, st, x in ((1, 100.0, 95.0, 103.0), (-1, 50.0, 53.0, 48.0)):
        assert np.isclose(C.net_r_vec(sd, e, st, x, costs), net_r(sd, e, st, x, costs=costs))


def test_blockboot_w_centred_and_first_trigger():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.standard_t(3, n)
    f = (rng.random(n) < 0.2).astype(float)
    w = rng.random(n)
    blk = np.arange(n) // 50
    D, se, t = C.blockboot_w(y, f, w, blk, rng, 400, 1.0)
    assert abs(np.nanmean(D)) < 3 * np.nanstd(D) / np.sqrt(400) + 1e-9
    assert np.all(se > 0)
    tr = C.first_trigger(np.asarray([0, 0, 2]), np.asarray([5, 3, 7]), np.asarray([True, True, False]), 3)
    assert tr.tolist() == [3, C.INF, C.INF]


def test_cells_and_verdicts():
    nul = {"a": np.linspace(-2, 2, 1001)}
    thr = C.lines(nul)
    m = C.mec_cell(-0.5, 0.1, thr, nul)
    assert m["pass"] and not m["contra"]
    o = C.ovl_cell(-0.5, 0.1, thr, nul)
    assert o["contra"] and not o["pass"]
    v = C.seg_verdicts({"IS": {"pass": True}, "HO": {"pass": False, "contra": False}})
    assert v == {"llm_in_sample": "supports", "clean_holdout": "inconclusive"}


def test_ovl_t_rows_matches_scalar():
    rng = np.random.default_rng(1)
    d = rng.normal(size=300)
    blk = np.arange(300) // 40
    s = C.ovl_t(d, blk)
    D, se, t = C.ovl_t_rows(d[None, :], blk)
    assert np.isclose(s["D"], D[0]) and np.isclose(s["se"], se[0])


def test_guard_refuses_outside():
    import pytest

    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
