"""Offline tests for TFREP (no lake, no network): sessions, the AS1 replica table against the frozen as1 on synthetic books,
the corrected statistic and its bootstrap, the WS05 part rule, the stop-slip ratio cell, the later-read date guard."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.tfrep import as1 as A
from ai_trader.research.tfrep import common as C
from ai_trader.research.tfrep import slip as S
from ai_trader.research.tfrep import ws05 as W


def test_universe_excludes_spy_and_dead_books():
    assert "SPYUSDT" not in C.TF_ALL and len(C.TF_ALL) == 36
    assert set(C.DEAD_BOOKS) <= set(C.TF_ALL) and not set(C.DEAD_BOOKS) & set(C.TF_AS1) and len(C.TF_AS1) == 34


def test_session_vectorised_matches_tfrisk():
    from ai_trader.research.tfrisk import common as T

    t = np.arange(C.ms(2026, 11, 20), C.ms(2026, 12, 31), 11 * C.MIN + 7_000, dtype=np.int64)
    assert np.array_equal(C.session_of(t), T.session_of(t))
    assert len(C.session_of(np.array([], np.int64))) == 0


def test_et_minutes_exact_across_dst():
    t = np.array([C.ms(2026, 11, 2, 14, 31), C.ms(2026, 10, 30, 13, 31), C.ms(2026, 12, 15, 14, 34, )], np.int64)
    assert C.et_minutes(t).tolist() == [9 * 60 + 31, 9 * 60 + 31, 9 * 60 + 34]


def _book(seed: int, n: int, ms0: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ofi = rng.standard_t(3, n) * 1000
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 2e-4, n) + 1e-5 * np.sign(np.r_[0, ofi[:-1]])))
    cov = np.where(rng.random(n) < 0.97, 1.0, 0.2)
    mid[rng.random(n) < 0.01] = np.nan
    return pl.DataFrame({"ms": ms0 + 3000 * np.arange(n, dtype=np.int64), "mid": mid, "ofi": ofi, "book_cov": cov,
                         "obi_l1": np.zeros(n), "low": mid, "high": mid, "spread_bps": np.ones(n)})


def test_replica_table_rebuilds_frozen_as1():
    from ai_trader.research.untested2 import flow3s as U

    ms0 = int(U.PART_B.timestamp() * 1000) - 6 * 3_600_000
    books = {"XUSDT": _book(1, 9000, ms0), "YUSDT": _book(2, 9000, ms0)}
    r, T = A.run_frozen(list(books), loader=lambda cat, sym: books[sym])
    cmp_ = A.compare_parent(r, A.parent_stat(T, int(U.PART_B.timestamp() * 1000)))
    assert cmp_["pass"], cmp_
    assert int(T["n"].sum()) == r["all"]["n_events"]


def test_corrected_point_and_bootstrap():
    R = pl.DataFrame({"symbol": ["X"] * 48 + ["Y"] * 48, "hour": list(range(48)) * 2, "day": [h // 24 for h in range(48)] * 2,
                      "s": [1.0] * 48 + [3.0] * 48, "nv": [1] * 96}).with_columns((pl.col("s") / pl.col("nv")).alias("m"))
    pt, series = A.corrected_point(R)
    assert pt == pytest.approx(2.0) and len(series) == 48
    d = A.boot_corrected(R, B=200, seed=3)
    assert len(d) == 200 and np.all((d >= 1.0) & (d <= 3.0))
    s = A.corrected_stats(R, 3, 0.1, B=200)
    assert s["pass"] and not s["fail"] and s["p"] < 0.01
    assert np.array_equal(A.boot_corrected(R, B=50, seed=9), A.boot_corrected(R, B=50, seed=9))


def test_ws05_part_rule():
    ok = {"lb95": 1.2, "ub95": 3.0, "p": 0.01}
    weak = {"lb95": 0.6, "ub95": 1.1, "p": 0.6}
    assert W.part_rule(ok, ok, True) == (True, False)
    assert W.part_rule(ok, weak, True) == (False, True)
    assert W.part_rule(ok, ok, False) == (False, False)
    assert W.part_rule({"rr": None}, ok, True) == (False, False)


def test_slip_ratio_cell_rule():
    rng = np.random.default_rng(0)
    s_out = rng.exponential(5, 4000)
    s_in = rng.exponential(25, 400)
    s = np.r_[s_in, s_out]
    ins = np.r_[np.ones(400, bool), np.zeros(4000, bool)]
    days = np.r_[np.arange(400) % 40, np.arange(4000) % 40]
    r = S.ratio_cell(s, ins, days, 1, min_in=100, min_days=10, B=300)
    assert r["gate_ok"] and r["ratio"] > 2 and r["pass"] and not r["fail"]
    r = S.ratio_cell(s_out[:800], np.r_[np.ones(400, bool), np.zeros(400, bool)], np.arange(800) % 40, 1, B=300)
    assert not r["pass"]


def test_later_reads_refuse_early():
    from ai_trader.research.tfrep import later as L

    with pytest.raises(SystemExit):
        L.check_date("REP-LQPX-TF-L", C.ms(2027, 3, 1))
    with pytest.raises(SystemExit):
        L.check_date("REP-WS05-10-TF-L", C.ms(2027, 3, 7))
    assert L.check_date("REP-WS05-10-TF-L", C.ms(2027, 3, 8))["as_of"] == C.ms(2027, 3, 1)


def test_two_part_rule():
    assert C.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_part(True, False, False, True)[2] == "contradicts"
    assert C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
