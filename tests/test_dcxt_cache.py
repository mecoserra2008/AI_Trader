"""DCXT Part C helpers: one-sided cTrader cache ticks, New York hour-of-week, run stems, split, calendar pooling, Holm."""

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import dcxt_cache as C
from ai_trader.research import dcxt_cache_report as CR


def _ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def test_fill_one_sided_within_session_and_carry():
    t0 = _ms(2025, 1, 6, 10, 0)
    d = pl.DataFrame({"t": [t0, t0 + 1000, t0 + 2000, t0 + 3_600_000, t0 + 3_601_000],
                      "bid": [0.0, 100.0, 0.0, 0.0, 101.0], "ask": [100.5, 0.0, 100.6, 101.5, 0.0]})
    out, last = C.fill_one_sided(d, None)
    # first row: bid never seen -> null; ffill inside the session; the 1 h gap starts a new session (no carry of the old bid)
    assert out["bid"].to_list() == [None, 100.0, 100.0, None, 101.0]
    assert out["ask"].to_list() == [100.5, 100.5, 100.6, 101.5, 101.5]
    assert last == (t0 + 3_601_000, 101.0, 101.5)
    nxt = pl.DataFrame({"t": [t0 + 3_602_000], "bid": [0.0], "ask": [101.7]})
    o2, _ = C.fill_one_sided(nxt, last)                       # carried across the day boundary (gap <= 15 min)
    assert o2.rows() == [(t0 + 3_602_000, 101.0, 101.7)]
    o3, _ = C.fill_one_sided(nxt.with_columns(pl.col("t") + 3_600_000), last)   # too far: not carried
    assert o3["bid"].to_list() == [None]


def test_how_ny_follows_dst():
    # Monday 00:00 New York = 05:00 UTC in winter, 04:00 UTC in summer
    assert C.how_ny(np.array([_ms(2025, 1, 6, 5, 0), _ms(2025, 7, 7, 4, 0)])).tolist() == [0, 0]
    assert C.how_ny(np.array([_ms(2025, 1, 10, 21, 59)])).tolist() == [4 * 24 + 16]   # Friday 16:59 NY


def test_prefix_has_no_dot_and_refuses_spy():
    assert "." not in C.prefix("BC", "USOIL.F", "C6", "S1")
    with pytest.raises(ValueError):
        C.refuse_spy(["SPYUSDT"])


def test_split_in_sample_only_series_has_empty_holdout():
    sp = C.split({"first_ms": _ms(2023, 4, 18), "last_ms": _ms(2025, 9, 28, 23, 59)})
    assert not sp["has_holdout"] and sp["n_days"] > (C.CUTOFF_MS - sp["day0_ms"]) // C.DAY
    sp2 = C.split({"first_ms": _ms(2023, 8, 16), "last_ms": _ms(2026, 8, 30, 23, 59)})
    assert sp2["has_holdout"]


def test_meta_cal_aligns_by_date_and_holm():
    d, x = CR.meta_cal([([1, 2, 3], [1.0, 2.0, 3.0]), ([2, 3, 4], [10.0, 20.0, 30.0])])
    assert d.tolist() == [1, 2, 3, 4] and x.tolist() == [1.0, 6.0, 11.5, 30.0]
    assert CR.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
