"""Offline tests for BOOKRES (synthetic arrays only; no data file is read)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.bookres import common as C


def test_zq_matches_numpy():
    rng = np.random.default_rng(0)
    for N, k in ((100, 0), (100, 1), (100, 3), (1000, 50), (50, 50)):
        nz = np.sort(rng.random(k) + 0.1)
        full = np.r_[np.zeros(N - k), nz]
        assert abs(C.zq(nz, N, 0.99) - np.quantile(full, 0.99)) < 1e-12


def test_decluster_gap():
    assert C.decluster(np.array([0, 5, 29, 30, 31, 61, 100]), 30).tolist() == [0, 30, 61, 100]


def test_hour_of_week_monday_zero():
    t = np.array([C.ms(datetime(2026, 11, 9, 0, 0, tzinfo=UTC)), C.ms(datetime(2026, 11, 15, 23, 30, tzinfo=UTC))])
    assert C.hour_of_week(t).tolist() == [0, 167]


def test_refill_formula():
    cfg = C.Cfg()
    d = np.full(80, 100.0)
    d[40:43] = [50.0, 40.0, 60.0]      # trough 40 at +1 from minute 40
    d[50] = 85.0                        # +10 from minute 40
    R, D0, tr = C.refill(d, 10, cfg)
    assert D0[40] == 100.0 and tr[40] == 40.0
    assert abs(R[40] - (85 - 40) / (100 - 40)) < 1e-12
    assert np.isnan(R[20])              # no hole
    d2 = d.copy()
    d2[50] = 500.0
    assert C.refill(d2, 10, cfg)[0][40] == 1.5   # capped


def test_thresholds_zero_included_and_history():
    cfg = C.Cfg(win=100, min_hist=50)
    liq = np.zeros(300)
    liq[[10, 60, 120, 200, 201, 250]] = [5, 1, 2, 3, 100, 4]
    cand = np.array([10, 60, 120, 250])
    thr = C.thresholds(liq, cand, 0, cfg)
    assert np.isnan(thr[0])                               # < min_hist
    w = liq[150:250]
    assert abs(thr[3] - np.quantile(w, 0.99)) < 1e-12     # window [i - 100, i - 1]


def test_delta_p_and_r():
    df = pl.DataFrame({"part": ["A", "B", "A"], "R10_e": [0.5, 0.7, np.nan], "R10_c": [0.4, 0.5, 0.1],
                       "mm_e": [1.0, 2.0, 1.0], "m2_e": [2.0, 2.0, 1.0], "mm_c": [1.0, 1.0, 1.0], "m2_c": [1.0, 1.0, 1.0]})
    d, n = C.delta_R(df, "R10")
    assert n == 2 and abs(d - 0.15) < 1e-12
    p, n = C.delta_P(df, "P")
    assert n == 3 and abs(p - (4 / 5 - 1.0)) < 1e-12


def test_lines_widest_centred():
    rng = np.random.default_rng(1)
    L = C.lines({"a": rng.normal(5, 1, 2000), "b": rng.normal(0, 2, 2000)})
    assert L["hi"] > 3.5 and L["lo"] < -3.5
    assert abs(L["families"]["a"]["mean"] - 5) < 0.1


def test_verdict_rules():
    assert C.verdict(0.2, [0.1, 0.1], -0.1, 0.1, 1) == "supports"
    assert C.verdict(0.2, [0.1, -0.01], -0.1, 0.1, 1) == "inconclusive"
    assert C.verdict(-0.2, [0.1, 0.1], -0.1, 0.1, 1) == "contradicts"
    assert C.verdict(-0.2, [-0.1, -0.1], -0.1, 0.1, -1) == "supports"
    assert C.verdict(0.2, [-0.1, -0.1], -0.1, 0.1, -1) == "contradicts"


def _synthetic_symbol(seed=0, days=10):
    win = C.Window(date(2026, 11, 7), date(2026, 11, 6 + days), date(2026, 11, 8), date(2026, 11, 7 + days),
                   (("A", date(2026, 11, 8), date(2026, 11, 12)), ("B", date(2026, 11, 12), date(2026, 11, 7 + days))),
                   datetime(2027, 1, 1, tzinfo=UTC))
    rng = np.random.default_rng(seed)
    n = win.n
    t = win.t0 + np.arange(n, dtype=np.int64) * C.MS_M
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    dep = np.exp(rng.normal(12, 0.3, n))
    g = pl.DataFrame({"symbol": ["XUSDT"] * n, "event_ts": t, "mid": mid, "depth_bid_25": dep / 2, "depth_ask_25": dep / 2,
                      "depth_bid_100": dep, "depth_ask_100": dep, "spread_bps": np.abs(rng.normal(2, 0.5, n)),
                      "obi_l1": rng.uniform(-1, 1, n), "book_cov": np.ones(n), "book_span_bps": np.full(n, 150.0),
                      "known_ts": t + 60_000})
    li = np.sort(rng.choice(np.arange(2000, n - 100), 300, replace=False))
    lq = pl.DataFrame({"minute": t[li], "liq": rng.exponential(1e4, len(li)), "liq_n": rng.integers(1, 6, len(li)),
                       "liq_long": rng.exponential(1e4, len(li)), "liq_short": rng.exponential(1e4, len(li))})
    return win, g, lq


def test_build_rows_and_worlds_run():
    win, g, lq = _synthetic_symbol()
    cfg = C.Cfg(min_hist=600)
    S = C.build_symbol("XUSDT", g, lq, win, cfg, int(lq["minute"].min()), None)
    assert len(S.ev) > 0
    assert np.all(np.diff(S.ev) >= 30)
    assert not S.cand[S.ev].any()
    er = C.event_rows(S, win)
    assert er.height == len(S.ev)
    assert set(er["part"].unique().to_list()) <= {"A", "B"}
    o, rows = C.worlds_symbol(S, win, ("R10", "P"), {"F1": 5, "F2": 5, "F4": 5}, np.random.default_rng(0), keep_rows=True)
    assert o[("R10", "F1")].shape == (5, 2, 2) and o[("P", "F4")].shape == (5, 2, 5)
    assert rows is not None and rows.height == 2 * len(S.ev)


def test_controls_exclude_liquidation_neighbourhood():
    win, g, lq = _synthetic_symbol(seed=3)
    S = C.build_symbol("XUSDT", g, lq, win, C.Cfg(min_hist=600), int(lq["minute"].min()), None)
    li = ((lq["minute"].to_numpy() - win.t0) // C.MS_M).astype(int)
    for i in li[:50]:
        assert not S.cand[max(i - 30, 0):i + 31].any()
