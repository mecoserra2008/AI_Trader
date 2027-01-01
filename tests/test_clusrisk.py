"""CLUSRISK offline tests: the concurrent pair census, J, code tables, placebo relabels and renaming, the ratio rule, the nominal
bootstrap, planting, daily marks, ES and the swap companion, the OSA rule and the later reads' date refusal (synthetic data only)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from ai_trader.research.clusrisk import common as C
from ai_trader.research.clusrisk import later as LT

H = C.H1
D0 = C.ms(2023, 1, 1)


def test_concurrent_pairs():
    sym = np.array([0, 1, 2, 0])
    side = np.array([1, 1, -1, 1])
    ent = np.array([D0, D0 + 2 * H, D0 + 3 * H, D0 + 10 * H])
    ext = np.array([D0 + 5 * H, D0 + 4 * H, C.INF, D0 + 12 * H])
    P = C.concurrent_pairs(sym, side, ent, ext)
    got = sorted(zip(P["a"].tolist(), P["b"].tolist(), strict=True))
    assert got == [(0, 1), (0, 2), (1, 2), (2, 3)]                 # (0, 3) same coin; 1 and 3 do not overlap
    same = {(int(a), int(b)): bool(s) for a, b, s in zip(P["a"], P["b"], P["same"], strict=True)}
    assert same[(0, 1)] and not same[(0, 2)] and not same[(2, 3)]
    assert all(P["t"][k] == ent[P["b"][k]] for k in range(len(P["t"])))


def test_joint_stop():
    why = np.array(["stop", "stop", "signal", "stop"])
    ext = np.array([D0, D0 + 20 * H, D0 + H, D0 + 30 * H])
    a, b = np.array([0, 0, 0, 1]), np.array([1, 2, 3, 3])
    assert C.joint_stop(why, ext, a, b, 24.0).tolist() == [True, False, False, True]
    assert C.joint_stop(why, ext, a, b, 12.0).tolist() == [False, False, False, True]


def _rows():
    return [{"origin_ms": D0, "btc_beta": ["B"], "parts": {"lab": {"members": {"A": "c0", "C": "c0", "D": "c1", "E": "c2"}}}},
            {"origin_ms": D0 + 30 * C.DAY, "btc_beta": [], "parts": {"lab": {"members": {"A": "c5", "B": "c5", "C": "c1", "D": "c1"}}}}]


def test_id_table_and_labels():
    syms = ["BTCUSDT", "A", "B", "C", "D", "E"]
    T = C.id_table(_rows(), syms, "lab")
    assert T[0, 0] == -1 and T[0, 2] == -1                           # BTC and btc_beta coins are out of the pool
    assert T[0, 1] == T[0, 3] != T[0, 4] and T[0, 5] >= 0
    assert T[1, 1] == T[1, 2] and T[1, 3] == T[1, 4] and T[1, 5] == -1
    LB = C.label_table(T, syms, {"A": "x", "C": "x", "D": "y"})
    assert LB[0, 1] == LB[0, 3] != LB[0, 4] and LB[0, 5] not in (LB[0, 1], LB[0, 4])


def test_relabel_and_rename_preserve_structure():
    rng = np.random.default_rng(0)
    T = np.array([[0, 0, 1, 1, 2, -1], [0, 0, 1, 1, 2, -1], [0, 1, 1, 2, -1, -1]])
    for pers in (True, False):
        P = C.relabel(T, rng, pers)
        for q in range(T.shape[0]):
            assert ((P[q] >= 0) == (T[q] >= 0)).all()
            assert sorted(np.bincount(P[q][P[q] >= 0]).tolist()) == sorted(np.bincount(T[q][T[q] >= 0]).tolist())
    P = C.relabel(T, np.random.default_rng(3), True)
    assert (P[0] == P[1]).all()                                      # persistent: a stable pool keeps its placebo pairing
    R = C.rename(T, np.random.default_rng(1))
    assert sorted(map(tuple, R.T.tolist())) == sorted(map(tuple, T.T.tolist()))


def test_ratio_and_cell():
    J = np.array([1, 0, 1, 0, 0, 0], bool)
    same = np.array([1, 1, 0, 0, 0, 0], bool)
    r, n, x = C.ratio(J, same, 0.25)
    assert (r, n, x) == (2.0, 2, 1)
    assert C.ratio(J, np.zeros(6, bool), 0.25)[0] is None
    nulls = [np.linspace(0.5, 1.5, 101), np.linspace(0.6, 1.4, 101)]
    c = C.ratio_cell(1.8, 30, nulls)
    assert c["pass"] and abs(c["hi"] - 1.45) < 1e-9 and c["lb_cal"] > 1
    assert not C.ratio_cell(1.48, 30, [np.linspace(0.5, 1.2, 101)])["pass"]      # below the 1.5 floor
    assert C.ratio_cell(0.4, 30, nulls)["contra"]


def test_boot_lb_and_plant():
    rng = np.random.default_rng(1)
    n = 3000
    blk = np.repeat(np.arange(30), n // 30)
    same = rng.random(n) < 0.2
    J = rng.random(n) < np.where(same, 0.3, 0.1)
    lb = C.boot_lb(J, same, blk, J.astype(float) * ~same, (~same).astype(float), rng, 499)
    assert lb is not None and 2.0 < lb < 3.0
    J0 = rng.random(n) < 0.1
    Jp = C.plant(J0, same, 2.0, 0.1, rng)
    assert abs(Jp[same].mean() / 0.1 - 2.0) < 0.3 and (Jp[~same] == J0[~same]).all()


def test_day_marks_sum_and_es():
    ts = np.arange(D0, D0 + 5 * C.DAY, H)
    c = 100 + np.arange(len(ts)) * 0.1
    costs = {"maker": 2.0, "peg_slip": 1.0, "taker": 5.5, "slip": 2.0}
    d, v = C.day_marks(ts, c, 1, 100.0, 95.0, D0 + 4 * H, D0 + 3 * C.DAY + 8 * H, 1.234, costs)
    assert abs(v.sum() - 1.234) < 1e-12
    assert d.tolist() == [D0 // C.DAY, D0 // C.DAY + 1, D0 // C.DAY + 2, D0 // C.DAY + 3]
    d2, v2 = C.day_marks(ts, c, -1, 100.0, 105.0, D0 + 4 * H, D0 + 6 * H, -0.5, costs)
    assert d2.tolist() == [D0 // C.DAY] and abs(v2.sum() + 0.5) < 1e-12
    x = np.arange(100, dtype=float)
    assert C.es(x) == 2.0 and C.es(x, 0.10) == 4.5
    assert np.allclose(C.es_rows(np.vstack([x, -x])), [2.0, -97.0])


def test_swap_and_d_cell():
    rng = np.random.default_rng(2)
    s0 = rng.standard_t(3, 600)
    blk = np.arange(600) // 30
    r = C.swap_test(s0, s0.copy(), blk, rng, 500)
    assert r["D"] == 0 and r["p_hi"] == 1.0
    nz = [np.linspace(-1, 1, 201)]
    assert C.d_cell(0.95, nz)["pass"] and C.d_cell(-0.95, nz)["contra"] and not C.d_cell(0.5, nz)["pass"]


def test_later_refuses_early():
    with pytest.raises(SystemExit):
        LT.read_mec(now=datetime(2027, 9, 13, tzinfo=UTC))
    with pytest.raises(SystemExit):
        LT.read_osa(now=datetime(2027, 9, 13, tzinfo=UTC))
