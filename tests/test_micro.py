"""Offline tests for block MICRO (registered 82a5790): PIT windows, event / markout definitions, verdict rule, guards."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.micro import build as B
from ai_trader.research.micro import common as C
from ai_trader.research.micro import events as E
from ai_trader.research.micro import stats as S


def test_roll_stats_uses_previous_candles_only():
    x = np.arange(10, dtype=float)
    mu, sd = C.roll_stats(x, 3, 2)
    assert np.isnan(mu[0]) and np.isnan(mu[1])          # fewer than 2 previous values
    assert mu[2] == pytest.approx(0.5)                   # x[0..1]
    assert mu[5] == pytest.approx(3.0)                   # x[2..4], never x[5]
    x2 = x.copy()
    x2[5] = 1e9                                          # changing x[t] must not change the window at t
    mu2, _ = C.roll_stats(x2, 3, 2)
    assert mu2[5] == mu[5]


def test_markouts_start_at_event_and_are_signed():
    lm = np.log(np.array([100.0, 101.0, 102.0, 99.0]))
    ev = np.array([0, 2])
    sign = np.array([1.0, -1.0])
    m = E.markouts(lm, ev, sign, 1)
    assert m[0] == pytest.approx(1e4 * np.log(1.01))
    assert m[1] == pytest.approx(-1e4 * np.log(99 / 102))
    assert np.isnan(E.markouts(lm, np.array([3]), np.array([1.0]), 1)[0])   # beyond the data: missing


def test_ofi_z_and_event_index_require_book_cov():
    n = 2000
    rng = np.random.default_rng(0)
    ofi = rng.normal(size=n)
    ofi[1500] = 50.0
    ofi[1600] = 50.0
    cov = np.ones(n)
    cov[1600] = 0.3                                      # invalid book: no event
    d = pl.DataFrame({"ofi": ofi, "book_cov": cov, "mid": np.full(n, 100.0)})
    ofi_v, z, sd = E.ofi_z(d)
    mid = E.usable_mid(d)
    ev = E.event_index(ofi_v, z, sd, mid)
    assert 1500 in ev and 1600 not in ev
    assert np.all(ev >= 600)                             # >= 600 valid previous candles


def test_part_split_and_dup_window():
    a = C.ms(datetime(2026, 11, 30, 23, 59, 57, tzinfo=UTC))
    b = C.ms(datetime(2026, 12, 1, tzinfo=UTC))
    assert list(C.part_of([a, b])) == ["A", "B"]
    assert list(C.in_dup([C.ms(datetime(2026, 12, 9, tzinfo=UTC)), C.ms(datetime(2026, 12, 19, tzinfo=UTC))])) == [True, False]


def test_verdict_rule():
    assert C.part_verdict(0.01, 0.99) == "supports"
    assert C.part_verdict(0.01, 0.99, p_adj=0.2) == "inconclusive"
    assert C.part_verdict(0.9, 0.01) == "contradicts"
    assert C.overall("supports", "supports") == "supports"
    assert C.overall("supports", "inconclusive") == "inconclusive"
    assert C.overall("supports", "contradicts") == "contradicts"
    h = C.holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.04) and h["c"] == pytest.approx(0.5)


def test_nw_test_threshold_direction():
    x = np.full(30, np.log(1.2)) + np.random.default_rng(1).normal(0, 0.01, 30)
    r = C.nw_test(x, 5, np.log(1.10), tdist=True)
    assert r["p_gt"] < 0.01 and r["p_lt"] > 0.99


def test_ols_hc3_recovers_slope():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    y = 1.0 - 0.5 * x + rng.normal(0, 0.1, 200)
    b, se = S.ols_hc3(np.column_stack([np.ones(200), x]), y)
    assert b[1] == pytest.approx(-0.5, abs=0.05) and se[1] > 0


def test_compact_late_flag_and_columns():
    t = datetime(2026, 12, 1, tzinfo=UTC)
    df = pl.DataFrame({"symbol": ["X", "X"], "event_ts": [t, t + timedelta(seconds=3)], "mid": [1.0, 1.1], "ofi": [1.0, -1.0],
                       "book_cov": [1.0, 0.4], "spread_bps": [2.0, 3.0], "buy_notional": [5.0, 0.0], "sell_notional": [0.0, 7.0],
                       "n_buy": [1, 0], "n_sell": [0, 2], "book_updates": [10, 20],
                       "known_ts": [t + timedelta(seconds=10), t + timedelta(seconds=3 + 70)]})
    c = B.compact(df)
    assert c.columns == ["symbol", "ms", "mid", "ofi", "book_cov", "spread_bps", "bn", "sn", "n_trades", "bu", "late"]
    assert c["late"].to_list() == [False, True]
    assert c["n_trades"].to_list() == [1, 2]


def test_guard_refuses_lake_and_config(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "config" / "x.yaml")
    assert C.guard(tmp_path / "ok" / "x.json").parent.is_dir()


def test_registered_constants():
    assert C.AS_OF == datetime(2026, 12, 29, 5, 30, tzinfo=UTC)
    assert C.SPLIT == datetime(2026, 12, 1, tzinfo=UTC) and C.END == datetime(2026, 12, 29, tzinfo=UTC)
    assert len(C.TIER_A) == 20 and "TRUMPUSDT" in C.TIER_A and len(C.MIN4_PAIRS) == 14
    assert C.HORIZONS[30] == 10 and C.HORIZONS[3600] == 1200
    assert set(C.SECONDARIES) == {"H-MIN-1a", "H-MIN-1s", "H-MIN-2", "H-MIN-4", "H-L2-MKH", "H-L2-OFIX"}
