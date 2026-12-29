"""LIQCOST unit tests (offline, synthetic)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.liqcost import common as C
from ai_trader.research.liqcost import data as D
from ai_trader.research.liqcost import later as L
from ai_trader.research.liqcost import run as R


def test_count_in_inclusive():
    x = np.array([1, 3, 5, 7])
    assert C.count_in(x, np.array([0, 3, 8]), np.array([3, 5, 9])).tolist() == [2, 2, 0]


def test_window_label_in_out_unknown():
    covered = np.arange(0, 100)
    lab = C.window_label(np.array([10, 20, 95]), np.array([15, 25, 105]), np.array([12]), covered)
    assert lab.tolist() == ["in", "out", "unknown"]
    # a known cluster minute wins over missing coverage
    assert C.window_label(np.array([200]), np.array([205]), np.array([203]), covered).tolist() == ["in"]


def test_ratio_q99_edges():
    s = np.r_[np.ones(100), np.full(100, 3.0)]
    ins = np.r_[np.zeros(100, bool), np.ones(100, bool)]
    assert C.ratio_q99(s, ins) == pytest.approx(3.0)
    assert not np.isfinite(C.ratio_q99(s, np.zeros(200, bool)))
    assert not np.isfinite(C.ratio_q99(np.r_[np.zeros(10), np.ones(10)], np.r_[np.zeros(10, bool), np.ones(10, bool)]))


def test_tier_matched_diff_weights_by_post_rows():
    cost = np.array([5.0, 1.0, 1.0, 10.0, 10.0, 6.0])
    post = np.array([True, False, False, True, True, False])
    tier = np.array([1, 1, 1, 2, 2, 2])
    # tier 1: 5 - 1 = 4 (1 post row); tier 2: 10 - 6 = 4 (2 post rows) -> 4
    assert R.tier_matched_diff(cost, post, tier) == pytest.approx(4.0)
    assert not np.isfinite(R.tier_matched_diff(cost, np.zeros(6, bool), tier))


def test_offsets_and_conservative_choice():
    o = C.offset_bp(np.array([99.0, 101.0, -1.0]), np.array([100.0, 100.0, 100.0]))
    assert o[0] == pytest.approx(1e4 * np.log(0.99)) and o[1] > 0 and np.isnan(o[2])
    co = C.conservative_offset(np.array([-50.0, 40.0]), np.array([-30.0, 60.0]), np.array([True, False]))
    assert co.tolist() == [-30.0, 40.0]


def test_cluster_ols_recovers_effect():
    rng = np.random.default_rng(1)
    n = 4000
    post = rng.random(n) < 0.2
    day = rng.integers(0, 30, n)
    y = 3.0 + 2.0 * post + rng.normal(0, 1, n)
    r = C.cluster_ols(y, np.column_stack([post.astype(float), np.ones(n)]), day, 0)
    assert r["beta"] == pytest.approx(2.0, abs=0.15) and r["p_gt0"] < 1e-6 and r["G"] == 30


def test_boot_ratio_deterministic():
    rng = np.random.default_rng(2)
    s = rng.exponential(5, 3000)
    ins = rng.random(3000) < 0.2
    d = rng.integers(0, 20, 3000)
    a = R.boot_ratio(s, ins, d, B=50, seed=7)
    b = R.boot_ratio(s, ins, d, B=50, seed=7)
    assert len(a) == 50 and np.allclose(a, b)
    assert C.p_gt(np.array([2.0, 3.0]), 1.0) == pytest.approx(1 / 3)
    assert C.p_lt(np.array([2.0, 3.0]), 1.0) == pytest.approx(1.0)


def test_px_join_day_pre_post_and_range():
    c3 = pl.DataFrame({"symbol": ["X"] * 3, "ms": [0, 3000, 6000], "mid": [100.0, 99.0, 98.0], "low": [99.9, 98.5, 97.0],
                       "high": [100.1, 99.5, 98.5], "spread_bps": [1.0, 1.0, 1.0], "book_cov": [1.0, 1.0, 0.2]})
    pr = pl.DataFrame({"symbol": ["X", "X"], "ts": [4000, 7000], "side": ["long", "long"], "price": [98.0, 96.0], "size": [1.0, 1.0],
                       "usd": [98.0, 96.0]})
    J = D.px_join_day(pr, c3)
    # print at 4.0 s: pre candle 0 (mid 100), post candle 3000 (mid 99); conservative = the one closer to zero for a long
    assert J["o_pre"][0] == pytest.approx(1e4 * np.log(98 / 100))
    assert J["o"][0] == pytest.approx(1e4 * np.log(98 / 99))
    assert J["in_range"][0] is False
    # print at 7.0 s: the post candle has book_cov 0.2 (unusable) -> o NaN
    assert not np.isfinite(J["o"][1])


def test_later_refuses_before_read_date():
    with pytest.raises(SystemExit):
        L.read(now=datetime(2027, 3, 7, tzinfo=UTC))


def test_guard_refuses_outside_paths():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "config" / "x.json")
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_part_split():
    assert C.part_of([C.ms(2026, 11, 30, 23, 59), C.ms(2026, 12, 1)]).tolist() == ["A", "B"]
