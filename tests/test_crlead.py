"""Offline tests for CRLEAD's pure pieces (no data, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.crlead import common as C


def test_ceil4_and_stop_counts():
    g0 = C.ms(2021, 1, 1)
    ex = np.array([g0 + C.H1, g0 + C.H4, g0 + C.H4 + 1, g0 + 3 * C.H4 - 1, C.INF])
    side = np.array([1, 1, -1, 1, 1])
    why = np.array(["stop", "stop", "stop", "signal", "open"], dtype=object)
    assert C.ceil4(ex[:2]).tolist() == [g0 + C.H4, g0 + C.H4]
    nl, ns = C.stop_counts(ex, side, why, g0, 4)
    assert nl.tolist() == [0, 2, 0, 0]
    assert ns.tolist() == [0, 0, 1, 0]


def test_threshold_and_bursts():
    nl = np.array([0, 1, 2, 3, 1, 0])
    ns = np.array([0, 0, 0, 1, 1, 2])
    K = C.threshold(nl, ns, np.ones(6, bool), 0.5)
    assert K == 2                                  # counts of bars with a stop: 1, 2, 4, 2, 2 -> median 2
    m, s = C.bursts(nl, ns, 2)
    assert m.tolist() == [False, False, True, True, False, True]
    assert s.tolist() == [0, 0, 1, 1, 0, -1]       # 3 of 4 = 75 % -> longs; 1 / 1 fails dominance
    m2, s2 = C.bursts(nl, ns, 2, None)
    assert m2.tolist() == [False, False, True, True, False, True]


def test_level_moves_sigma():
    rb = np.array([0.01, -0.02, 0.03, 0.0, 0.01])
    cs = C.level_cs(rb)
    assert cs[0] == 0 and cs[3] == pytest.approx(0.02)
    mv = C.moves(cs, np.array([0, 1, 3]), 2, 5)
    assert mv[0] == pytest.approx(-0.01) and mv[1] == pytest.approx(0.01) and mv[2] == pytest.approx(0.01)
    assert np.isnan(C.moves(cs, np.array([4]), 2, 5)[0])
    rng = np.random.default_rng(0)
    r = rng.standard_normal(2000) * 0.01
    s = C.sigma_at(r, np.full(2000, 10), np.array([1000, 100]))
    assert s[0] == pytest.approx(np.std(r[280:1000], ddof=1))
    assert np.isnan(s[1])
    s_low = C.sigma_at(r, np.full(2000, 3), np.array([1000]))
    assert np.isnan(s_low[0])                      # too few constituents


def test_vol_state_point_in_time():
    n = 6 * 200
    sig = np.linspace(1.0, 2.0, n)
    vs = C.vol_state(sig, np.arange(n))
    assert (vs[: 6 * 90] == -1).all()
    assert vs[-1] == 2                             # rising series: always the top tercile of its own past
    sig2 = sig.copy()
    sig2[-1] = 0.5
    assert C.vol_state(sig2, np.arange(n))[-1] == 0


def test_episodes_and_shifts():
    ib = np.array([10, 12, 40, 100])
    ep = C.episodes(ib, 18)
    assert ep.tolist() == [0, 0, 1, 2]
    n = 400
    era = np.zeros(n, np.int64)
    st = np.zeros(n, np.int64)
    ok = np.ones(n, bool)
    excl = np.zeros(n, bool)
    excl[52:54] = True                             # blocks the +1 week shift of the first episode (10 + 42, 12 + 42)
    cand = C.shift_candidates(ib, ep, era, st, ok, excl, 2)
    assert 42 not in cand[0].tolist() and 84 in cand[0].tolist()
    assert all(((ib[ep == q] + k) >= 0).all() and ((ib[ep == q] + k) < n).all() for q, c in enumerate(cand) for k in c)
    j, keep = C.placebo_draw(ib, ep, cand, np.random.default_rng(1))
    assert keep.all()
    assert (j[1] - j[0]) == 2                      # an episode moves together


def test_block_boot_lines_reading():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(200) + 5.0
    blk = np.repeat(np.arange(20), 10)
    b = C.block_boot(y, blk, rng, 2000)
    assert abs(np.mean(b)) < 0.05                  # centred
    fam = {"a": np.linspace(-1, 1, 101), "b": np.linspace(-2, 0.5, 101)}
    L = C.fam_lines(fam)
    assert L["hi"] == pytest.approx(0.9) and L["lo"] == pytest.approx(-1.875)
    assert C.reading(1.0, L) == {"pass": True, "contra": False}
    assert C.reading(-2.0, L) == {"pass": False, "contra": True}
    v = C.seg_verdicts(C.reading(1.0, L), C.reading(1.0, L))
    assert v == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    v2 = C.seg_verdicts(C.reading(0.0, L), C.reading(1.0, L))
    assert v2 == {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive"}
    ph, pl = C.pvals(0.95, fam)
    assert ph < 0.06 and pl > 0.9
    pw = C.power_above({"a": np.zeros(100)}, -0.1, {"hi": 0.05}, 0.2)
    assert pw == 1.0


def test_mean_cr1():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    d = C.mean_cr1(y, np.array([0, 0, 1, 1]))
    assert d["M"] == pytest.approx(2.5) and d["G"] == 2 and d["se"] > 0


def test_guard_refuses_outside_output():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
    assert str(C.guard(C.OUT / "x.json")).endswith("x.json")
