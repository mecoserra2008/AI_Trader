"""TFSESSX offline tests (no lake, no ext files): calendar, session function, D-EXT1H-QA rules, back-adjustment and the
frozen statistics on synthetic inputs."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.tfsessx import common as C
from ai_trader.research.tfsessx import data as DA
from ai_trader.research.tfsessx import stats as ST


def test_holidays_equal_seasonality_2024_2026():
    from ai_trader.features.seasonality import NYSE_HOLIDAYS

    assert {d.isoformat() for d in NYSE_HOLIDAYS if 2024 <= d.year <= 2026} == set(C.HOLIDAYS)


def test_session_equals_tfrisk_on_2026():
    from ai_trader.research.tfrisk import common as TC

    grid = np.arange(C.ms(2026, 3, 1), C.ms(2026, 4, 15), 15 * C.MIN, dtype=np.int64)
    assert np.all(C.session_of(grid) == TC.session_of(grid))
    grid = np.arange(C.ms(2026, 11, 20), C.ms(2026, 12, 31), 30 * C.MIN, dtype=np.int64)
    assert np.all(C.session_of(grid) == TC.session_of(grid))


def test_session_2024_2025_calendar():
    # 2025-01-09 (national day of mourning) is a closure; 2024-11-29 is an early close; DST: 09:30 ET = 13:30 UTC in July
    assert C.session_of([C.ms(2025, 1, 9, 15)])[0] == "closed_weekday"
    assert C.session_of([C.ms(2024, 11, 29, 18, 30)])[0] == "extended"        # 13:30 ET after the 13:00 early close
    assert C.session_of([C.ms(2024, 11, 29, 17, 30)])[0] == "us_cash"
    assert C.session_of([C.ms(2025, 7, 10, 13, 30)])[0] == "us_cash"
    assert C.session_of([C.ms(2025, 1, 10, 14, 0)])[0] == "extended"          # 09:00 ET in winter
    assert C.bar_session([C.ms(2025, 1, 10, 14, 0)])[0] == "us_cash"          # the 09:00 ET bar's midpoint is 09:30


def test_trade_date_and_expiry_weeks():
    assert C.trade_date([C.ms(2025, 3, 10, 23)])[0] == "2025-03-11"           # 19:00 ET belongs to the next Globex day
    w = C.expiry_weeks()
    assert {"2025-09-15", "2025-09-19", "2024-12-20", "2026-03-20"} <= w
    assert "2025-09-22" not in w and len(w) == 60


def test_futures_flags_defect_and_removal():
    t = np.array([C.ms(2025, 2, 3, 15 + i) for i in range(5)], np.int64)     # 10:00 .. 14:00 ET, consecutive
    o = np.array([100.0, 100.1, 100.6, 100.6, 100.7])
    c = np.array([100.1, 100.2, 100.6, 100.7, 100.8])
    d = pl.DataFrame({"t": t, "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": np.ones(5)})
    f = DA.futures_flags(d)
    assert f["defect"].tolist() == [False, False, True, False, False]       # 100.6 / 100.2 - 1 = 0.4 % > 0.25 %
    assert f["remove"].all()                                                 # the whole trade date goes


def test_adjust_removes_block_gap():
    t = np.arange(6, dtype=np.int64) * C.H1
    o = np.array([100, 101, 150, 151, 120, 121.0])
    c = np.array([101, 102, 151, 152, 121, 122.0])
    keep = np.array([True, True, False, False, True, True])
    a = DA.adjust(t, o, o + 1, o - 1, c, keep)
    r = np.diff(np.log(a["close"]))
    assert a["after_gap"].tolist() == [True, False, True, False]
    assert r[0] == pytest.approx(math.log(102 / 101))
    assert r[1] == pytest.approx(math.log(121 / 120))                       # the 102 -> 121 jump across the block is gone
    assert np.allclose(a["close"] / a["open"], np.asarray(c)[keep] / np.asarray(o)[keep])


def test_agg4h_partial_keeps_break_bucket():
    t = np.array([0, 1, 3, 4, 5, 6, 7, 9, 11], np.int64) * C.H1          # bucket 0: a closure hour inside; bucket 2: two bars
    o = np.arange(1, 10, dtype=float)
    q = DA.agg4h_partial(t, o, o + 1, o - 0.5, o + 0.5, bad=set())
    assert q["t"].tolist() == [0, 4 * C.H1, 8 * C.H1] and q["n_hours"].tolist() == [3, 4, 2]
    assert q["open"][0] == 1 and q["close"][0] == 3.5
    assert DA.agg4h_partial(t, o, o + 1, o - 0.5, o + 0.5, bad={0})["t"].tolist() == [4 * C.H1, 8 * C.H1]


def test_link4h_spans_own_hours():
    t = np.array([0, 1, 2, 3, 5, 8, 9, 10, 11], np.int64) * C.H1           # bucket 1 incomplete (hour 5 only)
    c = np.array([100, 101, 102, 103, 110, 111, 112, 113, 114.0])
    o = np.r_[100.0, c[:-1]]
    a = {"t": t, "open": o, "high": c + 1, "low": o - 1, "close": c, "after_gap": np.zeros(9, bool)}
    q = DA.link4h(a, DA.agg4h(t, o, c + 1, o - 1, c))
    r = np.diff(np.log(q["close"]))
    assert len(q["t"]) == 2 and r[0] == pytest.approx(math.log(114 / 110))     # linked to the hour-5 close, not 103


def test_ratio_test_recovers_known_ratio():
    rng = np.random.default_rng(1)
    n = 400
    B = np.full(n, 7.0)
    A = 2.0 * B * rng.chisquare(7, n) / 7
    r = ST.ratio_test(A, B, math.log(1.25), "up", n_boot=300)
    assert r["ratio"] == pytest.approx(2.0, rel=0.08)
    assert r["pass"] and not r["fail"] and r["p_an"] < 1e-6
    r0 = ST.ratio_test(B * rng.chisquare(7, n) / 7, B, math.log(1.25), "up", n_boot=300)
    assert not r0["pass"] and r0["fail"]


def test_stationary_weights_sum():
    for w in ST.stationary_weights(50, n_boot=20, chunk=7):
        assert np.all(w.sum(axis=1) == 50)


def test_g_test_null_and_effect():
    rng = np.random.default_rng(2)
    n, S, H = 300, 4, 5
    B = rng.chisquare(1, (n, S, H))
    A0 = rng.chisquare(1, (n, S))
    g0 = ST.g_quick(A0, B)
    assert abs(math.exp(g0["L"]) - 1) < 0.25 and not g0["pass_an"]
    g3 = ST.g_test(3 * A0, B, n_boot=200)
    assert g3["G"] == pytest.approx(3 * math.exp(g0["L"]), rel=1e-9)
    assert len(g3["G_symbol"]) == S


def test_span_test_ratio():
    days = np.repeat(np.arange(200), 10).astype(str)
    span = np.tile(np.r_[np.ones(3, bool), np.zeros(7, bool)], 200)
    rng = np.random.default_rng(3)
    y = np.where(span, rng.random(2000) < 0.30, rng.random(2000) < 0.05).astype(float)
    t = ST.span_totals(days, y, span)
    r = ST.span_test(t, n_boot=300)
    assert r["ratio"] == pytest.approx(r["rate_span"] / r["rate_other"])
    assert r["ratio"] > 3 and r["pass"]


def test_xfer_exact_transfer_inside_band():
    rng = np.random.default_rng(4)
    n = 30000
    ses = rng.choice(np.array(C.WEEKDAY_BUCKETS), n)
    f = {"us_cash": 2.0, "extended": 0.85, "closed_weekday": 0.6}
    s2 = np.full(n, 1e-6)
    r2 = np.array([f[x] for x in ses]) * s2 * rng.chisquare(1, n)
    cl = (np.arange(n) // 10).astype(str)
    r = ST.xfer_test(ses, cl, r2, s2, {b: math.log(v) for b, v in f.items()}, n_boot=200)
    assert r["all_inside"] and r["gain"] > 0 and r["pass"]


def test_two_part():
    assert ST.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert ST.two_part(True, False, False, True)[2] == "contradicts"


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def test_later_refuses_before_read_date():
    from ai_trader.research.tfsessx import later

    with pytest.raises(SystemExit):
        later.read(now_ms=C.ms(2027, 7, 5, 23))
