"""EDGE20 offline tests: the sign-flip test, blocks, the time-stop exit, the same-bet classes and the 3-slot book (synthetic data)."""

from __future__ import annotations

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as C

H = C.H1
D0 = C.ms(2023, 1, 1)


def test_block_ids_and_diffs():
    e = np.array([D0, D0 + 29 * C.DAY, D0 + 30 * C.DAY, D0 + 65 * C.DAY], np.int64)
    b = C.block_ids(e, D0)
    assert b.tolist() == [0, 0, 1, 2]
    u, d, n = C.block_diffs(b[:2], np.array([1.0, 2.0]), b[1:], np.array([5.0, 1.0, -1.0]))
    assert u.tolist() == [0, 1, 2]
    assert np.allclose(d, [5 - 3, 1, -1]) and n.tolist() == [3, 1, 1]


def test_flip_test_sign_and_calibration():
    rng = np.random.default_rng(1)
    r = C.flip_test(np.full(12, 1.0), 12.0, rng, 4000)
    assert r["D"] == 1.0 and r["pass"] and not r["contra"] and r["p_hi"] < 0.01
    r = C.flip_test(np.full(12, -1.0), 12.0, rng, 4000)
    assert r["contra"] and not r["pass"]
    # symmetric noise: false pass near 5 %
    hits = sum(C.flip_test(rng.normal(size=20), 20.0, rng, 500)["pass"] for _ in range(400))
    assert hits / 400 < 0.09
    assert C.flip_test(np.zeros(0), 1.0, rng)["D"] is None


def test_verdicts():
    p, c, n = {"pass": True, "contra": False}, {"pass": False, "contra": True}, {"pass": False, "contra": False}
    assert C.verdicts({"E1": p, "E2": p, "HO": p}, ("E1", "E2")) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert C.verdicts({"E1": p, "E2": c, "HO": c}, ("E1", "E2")) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}
    assert C.verdicts({"E1": p, "E2": n, "HO": p}, ("E1", "E2")) == {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive"}


def test_boot_worlds_shapes_and_shift():
    rng = np.random.default_rng(2)
    W, Wn = C.boot_worlds(np.array([1.0, -1.0, 0.0]), np.array([2.0, 3.0, 5.0]), 7, rng, 0.5)
    assert W.shape == (7, 3) and Wn.shape == (7, 3)
    W0, Wn0 = C.boot_worlds(np.array([0.0, 0.0]), np.array([2.0, 2.0]), 3, np.random.default_rng(0), 1.0)
    assert np.allclose(W0, 2.0) and np.allclose(Wn0, 2.0)


def test_t_stat_and_design_rule():
    d, w = np.array([1.0, 2.0, 3.0, 2.0]), np.array([1.0, 1.0, 1.0, 1.0])
    D, t = C.t_stat(d, w)
    z = d - 2.0
    assert abs(D[0] - 2.0) < 1e-12 and abs(t[0] - 2.0 / (np.sqrt(4 / 3 * (z @ z)) / 4)) < 1e-12
    D2, t2 = C.t_stat(np.vstack([d, -d]), np.vstack([w, w]))
    assert np.allclose(D2, [2, -2]) and np.allclose(t2, [t[0], -t[0]])
    nulls = [np.linspace(-1, 1, 101), np.linspace(-2, 0.5, 101)]
    thr = C.design_thresholds(nulls)
    assert abs(thr["hi"] - np.percentile(nulls[0], 95)) < 1e-12 and abs(thr["lo"] - np.percentile(nulls[1], 5)) < 1e-12
    assert C.design_cell(5.0, nulls, thr)["pass"] and C.design_cell(-5.0, nulls, thr)["contra"]
    c = C.design_cell(0.0, nulls, thr)
    assert not c["pass"] and not c["contra"]
    r = C.boot_t(np.full(10, 1.0) + np.random.default_rng(4).normal(0, 0.1, 10), np.ones(10), np.random.default_rng(5), 499)
    assert r["pass"] and r["D"] > 0


def test_time_stop_exit():
    t0 = C.ms(2023, 3, 1, 4)                          # entry on a 4h close
    ts = np.arange(t0, t0 + 200 * H, H, dtype=np.int64)    # 1h bar opens from the entry close
    j = B.time_stop_exit(ts, t0, t0 + 150 * H, 72.0)
    assert ts[j] + H == t0 + 72 * H
    assert B.time_stop_exit(ts, t0, t0 + 72 * H, 72.0) is None        # own exit at the same instant comes first
    assert B.time_stop_exit(ts, t0, t0 + 40 * H, 72.0) is None
    gap = np.delete(ts, [71, 72])                                       # the bar ending at +72 h missing -> next 4h close (+76 h)
    j = B.time_stop_exit(gap, t0, None, 72.0)
    assert gap[j] + H == t0 + 76 * H
    path = {"ts": ts, "c": np.linspace(100, 120, len(ts))}
    r, fired = B.time_stop_r({"side": 1, "entry": 100.0, "stop": 90.0, "entry_ms": t0, "exit_ms": t0 + 150 * H, "net_r": 9.9}, path, 72.0,
                             costs={"maker": 0.0, "taker": 0.0, "slip": 0.0, "peg_slip": 0.0})
    assert fired and abs(r - (path["c"][71] - 100) / 10) < 1e-12
    r, fired = B.time_stop_r({"side": 1, "entry": 100.0, "stop": 90.0, "entry_ms": t0, "exit_ms": t0 + 30 * H, "net_r": -1.0}, path, 72.0)
    assert not fired and r == -1.0


def _rows():
    o1, o2 = C.ms(2021, 1, 1), C.ms(2021, 2, 1)
    r1 = {"origin_ms": o1, "btc_beta": ["ETHUSDT"], "parts": {"lab": {"members": {"AAA": "c1", "BBB": "c1", "CCC": "c2", "ZZZ": "c2"}},
                                                             "all": {"members": {"AAA": "c1", "BBB": "c1", "CCC": "c2", "ZZZ": "c2"}}}}
    r2 = {"origin_ms": o2, "btc_beta": ["ETHUSDT", "AAA"], "parts": {"lab": {"members": {"BBB": "c1", "CCC": "c1"}},
                                                                    "all": {"members": {"BBB": "c1", "CCC": "c1"}}}}
    return [r1, r2]


def test_classes_tables():
    K = B.Classes(["BTCUSDT", "ETHUSDT", "AAA", "BBB", "CCC", "DDD"], {"ETHUSDT": "l1", "AAA": "l1", "BBB": "defi", "DDD": "defi"}, rows=_rows())
    sec, lab = K.table("sector"), K.table("lab")
    assert sec[0]["ETHUSDT"] == {"btc_beta", "sector:l1"} and sec[0]["AAA"] == {"sector:l1"}
    assert "btc_beta" in sec[0]["DDD"]                     # no 720 h history at the origin -> unknown -> btc_beta (fail closed)
    assert lab[0]["AAA"] == {"clus:c1"} and lab[0]["ETHUSDT"] == {"btc_beta"}
    assert lab[0]["CCC"] == {"clus:c2"}                    # shares c2 with a coin outside the list: a real cluster, no in-list partner
    assert lab[1]["AAA"] == {"btc_beta"} and lab[1]["BBB"] == lab[1]["CCC"] == {"clus:c1"}
    assert all(v == frozenset() for v in K.table("none")[0].values())
    assert K.origin_index([C.ms(2021, 1, 15), C.ms(2021, 3, 1)]).tolist() == [0, 1]
    rng = np.random.default_rng(3)
    p = K.permuted("lab", rng)
    assert sorted(p[0].values()) == sorted(K.parts["lab"][0][s] for s in K.parts["lab"][0])
    ps = K.permuted("sector", rng)
    assert sorted(ps[0].values()) == sorted(K.labels.values())


def test_run_book_slots_and_clause():
    K = B.Classes(["BTCUSDT", "ETHUSDT", "AAA", "BBB", "CCC", "DDD"], {"AAA": "l1", "CCC": "l1"}, rows=_rows())
    t = C.ms(2021, 1, 10)
    mk = lambda s, a, b, r: {"symbol": s, "entry_ms": t + a * H, "exit_ms": None if b is None else t + b * H, "net_r": r}  # noqa: E731
    closed = [mk("AAA", 0, 100, 1.0), mk("BBB", 4, 50, -1.0), mk("CCC", 8, 60, 2.0), mk("ETHUSDT", 12, 30, 0.5), mk("DDD", 16, 40, 0.1),
              mk("CCC", 64, 90, 0.3)]
    cd = B.candidates(closed, [], ["BTCUSDT", "ETHUSDT", "AAA", "BBB", "CCC", "DDD"])
    oi = K.origin_index(cd["entry_ms"])
    none = B.run_book(cd, oi, K.table("none"), slots=3)
    assert none["admitted"].tolist() == [True, True, True, False, False, True]
    lab = B.run_book(cd, oi, K.table("lab"), slots=3, keep_open=True)
    # BBB shares c1 with AAA -> clause; CCC (c2) admitted; ETH btc_beta admitted; DDD then finds the 3 slots full
    assert lab["admitted"].tolist() == [True, False, True, True, False, True]
    assert lab["why"].tolist() == [0, 2, 0, 0, 1, 0]
    sec = B.run_book(cd, oi, K.table("sector"), slots=3)
    # CCC shares sector l1 with AAA -> clause; BBB admitted (no label, not btc_beta)
    assert sec["admitted"][1] and not sec["admitted"][2]
    tab = K.table("sector")
    assert B.conflict(tab, 0, "CCC", ("AAA",)) and not B.conflict(tab, 0, "BBB", ("AAA",))
    eb = B.era_blocks(cd, none["admitted"], lab["admitted"], "E1")
    assert abs(eb["d"].sum() - ((1 + 2 + 0.5 + 0.3) - (1 - 1 + 2 + 0.3))) < 1e-12
