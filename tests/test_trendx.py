"""TRENDX (offline): trade layer with an entry mask, net R / daily path, cost model, slot selection and simulation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.trendx import common as C


def _bars(n=60, drift=0.01, start=100.0):
    c = start * np.exp(np.cumsum(np.full(n, drift)))
    o = np.r_[start, c[:-1]]
    h = np.maximum(o, c) * 1.001
    lo = np.minimum(o, c) * 0.999
    return o, h, lo, c


def test_walk_entry_next_open_and_signal_exit():
    o, h, lo, _c = _bars()
    s = np.zeros(60)
    s[10:30] = 0.5
    s[30:] = -0.1
    trs = C.walk(o, h, lo, s, np.full(60, 0.05))
    t = trs[0]
    assert t.side == 1 and t.di == 10 and t.ei == 11 and t.entry == o[11]
    assert t.why == "signal" and t.xi == 31 and t.exit == o[31]          # exit decided at close 30, filled at the next open
    assert math.isclose(t.stop, o[11] * math.exp(-4.0 * 0.05))


def test_walk_mask_blocks_entries_but_not_exits():
    o, h, lo, _c = _bars()
    s = np.zeros(60)
    s[10:30] = 0.5
    allow = np.zeros(60, bool)
    allow[20] = True
    trs = C.walk(o, h, lo, s, np.full(60, 0.05), allow)
    assert len(trs) == 1 and trs[0].di == 20 and trs[0].ei == 21 and trs[0].xi == 31


def test_walk_stop_gap_and_rearm():
    o, h, lo, _c = _bars(drift=0.0)
    s = np.zeros(60)
    s[5:] = 0.6
    lo = lo.copy()
    o = o.copy()
    o[8], lo[8] = 50.0, 49.0                              # gap through the stop
    trs = C.walk(o, h, lo, s, np.full(60, 0.02))
    st = trs[0]
    assert st.why == "stop" and st.xi == 8 and st.exit == 50.0
    assert len(trs) == 1                                  # s stays +0.6 after the stop: never re-armed, no re-entry
    s2 = s.copy()
    s2[20] = 0.0
    trs2 = C.walk(o, h, lo, s2, np.full(60, 0.02))
    assert trs2[1].di == 21                               # re-armed at the flat close 20, re-entered at 21


def test_walk_forced_last_and_open():
    o, h, lo, _c = _bars()
    s = np.full(60, 0.5)
    s[:5] = 0.0
    assert C.walk(o, h, lo, s, np.full(60, 0.05))[-1].why == "open"
    assert C.walk(o, h, lo, s, np.full(60, 0.05), forced_last=True)[-1].why == "delist"


def _inst(o, c, fund=None, t24=1e9):
    n = len(c)
    return C.Inst("X", np.arange(n) + C.D0 + 10, o, c, np.zeros(n) if fund is None else fund, C.exit_cost(np.full(n, t24)),
                  C.exit_cost(np.full(n, t24), stress=True))


def test_trade_pnl_path_sums_to_R_and_costs():
    o, h, lo, c = _bars()
    s = np.zeros(60)
    s[10:30] = 0.5
    s[30:] = -0.1
    trs = C.walk(o, h, lo, s, np.full(60, 0.05))
    book, rows = np.zeros(C.ND), []
    C.trade_pnl(_inst(o, c), trs, 0.5, book, rows=rows)
    t = trs[0]
    cout = C.exit_cost(np.array([1e9]))[0]
    den = abs(t.entry - t.stop) + t.entry * (C.C_IN + cout)
    R = (t.exit - t.entry - C.C_IN * t.entry - cout * t.exit) / den
    assert math.isclose(rows[0][6], R, rel_tol=1e-9)
    assert math.isclose(book.sum(), 0.5 * R, rel_tol=1e-9)
    # long pays positive funding
    book2, rows2 = np.zeros(C.ND), []
    C.trade_pnl(_inst(o, c, fund=np.full(60, 1e-4)), trs, 1.0, book2, rows=rows2)
    assert rows2[0][6] < R and math.isclose(book2.sum(), rows2[0][6], rel_tol=1e-9)


def test_exit_cost_model():
    hs = C.half_spread(np.array([1e6, 2e7, 1e9]))
    assert hs[0] > hs[1] > hs[2] > 0
    base = C.exit_cost(np.array([1e9]))[0]
    assert math.isclose(base, C.TAKER + C.SLIP)                              # liquid: the 2 bp slip binds
    st = C.exit_cost(np.array([1e9, 5e7, 1e6]), stress=True)
    assert np.allclose(st, C.TAKER + np.array([10e-4, 25e-4, 60e-4]))


def _market(n=600, syms=("AAA", "BBB", "CCC")):
    from ai_trader.research.trendx import slots as S

    a = {}
    rng = np.random.default_rng(1)
    cts = (np.arange(n) + 1) * C.H4 + (C.IS0 - 10) * C.DAY
    for k, sym in enumerate(syms):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0005 * (k + 1), 0.01, n)))
        o = np.r_[100.0, c[:-1]]
        sa = np.zeros(n)
        sa[S.LB6 - 10:] = 0.4 + 0.1 * k                      # all three want in at the same close
        a[sym] = {"cts": cts, "o": o, "h": np.maximum(o, c) * 1.0001, "l": np.minimum(o, c) * 0.9999, "c": c, "s_a": sa, "s_b": np.zeros(n),
                  "sigma": np.full(n, 0.05), "turnover": np.full(n, 1e8 * (3 - k)), "bday": (cts - 1) // C.DAY, "fund": np.zeros(n),
                  "cout": C.exit_cost(np.full(n, 1e9)), "cout_stress": C.exit_cost(np.full(n, 1e9), stress=True)}
    grid = np.unique(cts)
    at = {s: {int(x): i for i, x in enumerate(a[s]["cts"])} for s in syms}
    dr = pd.DataFrame({s: pd.Series(np.log(a[s]["c"][::6])).diff().to_numpy() for s in syms}, index=np.arange(len(a[syms[0]]["c"][::6])) + int(cts[0] // C.DAY))
    dt = pd.DataFrame({s: np.full(len(dr), 6e8 * (3 - i)) for i, s in enumerate(syms)}, index=dr.index)
    return S.Market(list(syms), set(), a, grid, at, dr, dt)


def test_slot_rules_pick_as_declared():
    from ai_trader.research.trendx import slots as S

    M = _market()
    cands = [(0, "zoo", "AAA", 0.4, 0.05), (2, "zoo", "BBB", 0.5, 0.05), (4, "zoo", "CCC", -0.6, 0.05)]
    g = int(M.grid[-1])
    rng = np.random.default_rng(0)
    assert [c[2] for c in S.order("FC", cands, M, g, [], rng, 30, 1)] == ["AAA"]
    assert [c[2] for c in S.order("SIG", cands, M, g, [], rng, 30, 2)] == ["CCC", "BBB"]
    assert [c[2] for c in S.order("LIQ", cands, M, g, [], rng, 30, 1)] == ["AAA"]      # highest turnover
    assert len(S.order("CORR", cands, M, g, [("AAA", 1)], rng, 60, 2)) == 2
    assert sorted(c[2] for c in S.order("RND", cands, M, g, [], rng, 30, 3)) == ["AAA", "BBB", "CCC"]


def test_simulate_respects_slots_and_weights():
    from ai_trader.research.trendx import slots as S

    M = _market()
    one = S.simulate(M, 1, "FC")
    three = S.simulate(M, 3, "FC")
    syms1 = {r[1] for r in one["rows"]}
    assert all(abs(r[8] - 1.0) < 1e-12 for r in one["rows"]) and all(abs(r[8] - 1 / 3) < 1e-12 for r in three["rows"])
    assert syms1 <= {"AAA"}                                   # FC takes the first symbol and holds it (signal never flips)
    assert three["idle_IS"] < one["idle_IS"] + 1e-12 or one["idle_IS"] == 0.0


def test_compare_and_dsr():
    rng = np.random.default_rng(3)
    a = np.zeros(C.ND)
    b = np.zeros(C.ND)
    a[C.IS0 - C.D0:] = rng.normal(0.002, 0.01, C.ND - (C.IS0 - C.D0))
    b[C.IS0 - C.D0:] = rng.normal(0.0, 0.01, C.ND - (C.IS0 - C.D0))
    r = C.compare(a, b)
    assert r["llm_in_sample"]["diff"]["diff"] > 0 and r["verdict"]["verdict"] in ("supports", "inconclusive")
    d = C.dsr(1.0, 1500, 0.1, 876)
    assert 0 <= d["dsr"] <= 1 and d["sr0_ann"] > 0
    assert C.binom_sf(5, 10, 0.15) < 0.05


def test_refuse_spy():
    with pytest.raises(ValueError):
        C.refuse_spy(["BTCUSDT", "SPYUSDT"])
