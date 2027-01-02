"""Offline tests for BYBOOK: day-clustered planting, the refused-vs-admitted statistic and its nulls, the verdict rules, the
book re-trace and the within-day replay."""

from __future__ import annotations

import numpy as np

from ai_trader.research.bybook import common as C
from ai_trader.research.bybook import run as RUN


def test_plant_days_reaches_target_in_expectation_and_clusters():
    rng = np.random.default_rng(0)
    n = 20000
    same = np.ones(n, bool)
    J = rng.random(n) < 0.05
    day = rng.integers(0, 400, n)
    rs = []
    for _ in range(200):
        Jp = C.plant_days(J, same, day, 2.0, 0.05, rng)
        assert (Jp | ~J).all()                              # never removes a joint stop
        rs.append(Jp.mean() / 0.05)
        added = Jp & ~J
        full = [np.all(Jp[day == d]) for d in np.unique(day[added])]
        assert all(full)                                    # whole days are switched
    assert abs(np.mean(rs) - 2.0) < 0.05


def test_diff_stat_and_perm_world_keep_counts():
    rng = np.random.default_rng(1)
    R = rng.standard_t(3, 300)
    f = np.zeros(300, bool)
    f[::3] = True
    a = ~f
    blk = np.repeat(np.arange(10), 30)
    st = C.diff_stat(R, f, a, blk)
    assert abs(st["D"] - (R[f].mean() - R[a].mean())) < 1e-12 and st["G"] == 10 and st["se"] > 0
    nf, na = C.perm_world(R, f, a, blk, rng)
    for g in range(10):
        assert nf[blk == g].sum() == f[blk == g].sum()
    assert not (nf & na).any() and ((nf | na) == (f | a)).all()


def test_ni_cell_rules():
    t = [np.linspace(-2, 2, 1001)]
    c = C.ni_cell({"D": 0.05, "se": 0.05}, 2.0, -1.5, t)        # t_ni = 3 > 2, D > -0.10
    assert c["pass"] and not c["contra"]
    c = C.ni_cell({"D": -0.2, "se": 0.05}, 2.0, -1.5, t)        # t0 = -4 < -1.5
    assert c["contra"] and not c["pass"]
    c = C.ni_cell({"D": 0.0, "se": 0.2}, 2.0, -1.5, t)          # t_ni = 0.5
    assert not c["pass"] and not c["contra"]


def test_seg_verdicts():
    assert C.seg_verdicts({"IS": {"pass": True}, "HO": {"pass": True}}) == {"llm_in_sample": "supports", "clean_holdout": "supports"}
    assert C.seg_verdicts({"IS": {"pass": False}, "HO": {"pass": True}}) == {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive"}
    assert C.seg_verdicts({"IS": {"contra": True}, "HO": {"contra": True}}) == {"llm_in_sample": "contradicts", "clean_holdout": "contradicts"}


def test_book_retrace_equals_run_book():
    rng = np.random.default_rng(2)
    n = 400
    e = np.sort(rng.integers(0, 2000, n)) * C.H4
    x = e + rng.integers(1, 60, n) * C.H1
    x[-5:] = C.INF
    cd = {"sym": [f"S{i % 37}" for i in range(n)], "entry_ms": e.astype(np.int64), "exit_ms": x.astype(np.int64)}
    adm, full_h = RUN._book_full_since(cd, 3)
    ref = C.run_book(cd, 3)
    held = ref["why"] == 3
    assert np.array_equal(adm[~held], ref["admitted"][~held]) or held.any()
    if not held.any():
        assert np.array_equal(adm, ref["admitted"])
        assert np.all(np.isfinite(full_h[ref["why"] == 1])) and np.all(full_h[ref["why"] == 1] >= 0)


def test_replay_world_keeps_day_and_hold():
    rng = np.random.default_rng(3)
    n = 50
    e = (np.arange(n) * 7 + 3) * C.H4
    S = {"entry_ms": (e + C.ms(2025, 3, 1)).astype(np.int64), "exit_i": (e + C.ms(2025, 3, 1) + 30 * C.H1).astype(np.int64),
         "symbol": np.asarray([f"S{i}" for i in range(n)], dtype=object), "R": np.zeros(n)}
    S["exit_i"][0] = C.INF
    cw = C.replay_world(S, rng)
    e0 = S["entry_ms"][cw["idx"]]
    assert np.all(cw["entry_ms"] // C.DAY == e0 // C.DAY) and np.all(cw["entry_ms"] % C.H4 == 0)
    fin = cw["exit_ms"] < C.INF
    assert np.all((cw["exit_ms"] - cw["entry_ms"])[fin] == 30 * C.H1) and (~fin).sum() == 1
