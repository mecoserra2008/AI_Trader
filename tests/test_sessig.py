"""SESSIG offline tests (synthetic inputs only; no lake reads)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.sessig import common as C
from ai_trader.research.sessig import data as DA
from ai_trader.research.sessig import stats as ST


def _ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def test_first_passage_known_answer():
    hours = np.arange(10, dtype=np.int64)
    entry = np.full(10, 100.0)
    hi = np.array([100.5, 101, 102, 103.1, 100, 100, 100, 100, 100, 100])
    lo = np.array([99.5, 99, 98, 97, 96.9, 100, 100, 100, 100, 100])
    v, a, b = ST.first_passage(hours, entry, hi, lo, np.full(10, math.log(1.03)), 4)
    assert v.tolist() == [True] * 7 + [False] * 3
    assert a.tolist() == [True] * 5 + [False] * 5
    assert b.tolist() == [True] * 4 + [False] * 6


def test_first_passage_needs_consecutive_hours():
    hours = np.array([0, 1, 2, 4, 5, 6, 7], np.int64)
    v, _, _ = ST.first_passage(hours, np.full(7, 100.0), np.full(7, 100.0), np.full(7, 100.0), np.full(7, 0.01), 3)
    assert v.tolist() == [True, False, False, True, True, False, False]


def test_window_sums_and_close():
    hours = np.arange(6, dtype=np.int64)
    f = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s = ST.window_factor_sum(hours, f, 3)
    assert s[:4].tolist() == [6.0, 9.0, 12.0, 15.0] and np.isnan(s[4:]).all()
    c = ST.window_close(hours, f, 2)
    assert c[:5].tolist() == [2.0, 3.0, 4.0, 5.0, 6.0] and np.isnan(c[5])


def test_gap_rule_and_boot_pairing():
    rng = np.random.default_rng(0)
    k = 400
    inv = np.repeat(np.arange(k), 10)
    cash = np.tile(np.r_[np.ones(3, bool), np.zeros(7, bool)], k)
    y = np.where(cash, rng.random(4000) < 0.4, rng.random(4000) < 0.2).astype(float)
    t = ST.diff_parts(inv, k, y, cash, np.ones(4000, bool))
    g, rc, rb = ST.diff_point(t)
    assert abs(rc - y[cash].mean()) < 1e-12 and abs(rb - y.mean()) < 1e-12 and abs(g - (rc - rb)) < 1e-12
    bt = ST.diff_boot({"a": t, "b": t}, k, n_boot=200)
    assert np.allclose(bt["a"], bt["b"])               # same weights -> paired draws
    r = ST.gap_rule(t, bt["a"])
    assert r["point_ok"] and r["lb_ok"] and r["p"] < 0.05 and r["p_an"] < 0.05
    # the analytic SE is close to the bootstrap SD
    assert 0.6 < r["se_an"] / np.std(bt["a"]) < 1.6


def test_ratio_rule():
    rng = np.random.default_rng(1)
    k = 500
    inv = np.repeat(np.arange(k), 10)
    cash = np.tile(np.r_[np.ones(3, bool), np.zeros(7, bool)], k)
    allm = np.ones(5000, bool)
    yh = np.where(cash, rng.random(5000) < 0.40, rng.random(5000) < 0.20).astype(float)
    ys = np.where(cash, rng.random(5000) < 0.21, rng.random(5000) < 0.20).astype(float)
    th, ts = ST.diff_parts(inv, k, yh, cash, allm), ST.diff_parts(inv, k, ys, cash, allm)
    b = ST.diff_boot({"h": th, "s": ts}, k, n_boot=300)
    r = ST.ratio_rule(th, ts, b["h"], b["s"])
    assert r["evaluable"] and r["R"] < 0.5 and r["ub_ok"] and r["p"] < 0.05
    z = ST.diff_parts(inv, k, np.zeros(5000), cash, allm)
    bz = ST.diff_boot({"z": z}, k, n_boot=50)["z"]
    rz = ST.ratio_rule(z, z, bz, bz)
    assert not rz["evaluable"] and not rz["ub_ok"] and not rz["fail"]


def test_lr_rule_directions():
    b = np.random.default_rng(2).normal(0.8, 0.05, 2000)
    up = ST.lr_rule({"L": 0.8, "boot": b, "se_an": 0.05, "n": 10, "clusters": 5}, math.log(1.1), math.log(1.3), "up")
    assert up["bound_ok"] and up["point_ok"] and up["p"] < 0.01 and not up["fail"]
    dn = ST.lr_rule({"L": -0.8, "boot": -b, "se_an": 0.05, "n": 10, "clusters": 5}, math.log(1 / 1.1), math.log(0.77), "down")
    assert dn["bound_ok"] and dn["point_ok"] and dn["p"] < 0.01


def test_spearman_trait():
    x = np.arange(30.0)
    r = ST.spearman_trait(x, x + np.random.default_rng(3).normal(0, 2, 30), n_boot=300)
    assert r["rho"] > 0.9 and r["pass"] and not r["contra"]
    r0 = ST.spearman_trait(x, np.random.default_rng(4).permutation(x), n_boot=300)
    assert not r0["pass"]
    assert ST.spearman_trait(np.arange(3.0), np.arange(3.0))["rho"] is None


def test_sessions_and_reopen_flags():
    # 2026-12-14 Mon: 09:00 UTC = 04:00 EST (week reopen); 15:00 UTC = 10:00 EST cash; 2026-12-13 Sun 23:00 UTC = 18:00 EST
    ts = np.array([_ms(2026, 12, 14, 9), _ms(2026, 12, 14, 15), _ms(2026, 12, 13, 23), _ms(2026, 12, 12, 12),
                   _ms(2027, 1, 19, 9), _ms(2026, 7, 6, 8)], np.int64)
    s = C.session_of(ts)
    assert s.tolist()[:4] == ["extended", "us_cash", "closed_weekday", "weekend"]
    f = DA.reopen_flags(ts)
    assert f["monday_0400"].tolist() == [True, False, False, False, False, True]      # 07-06 Mon 08:00 UTC = 04:00 EDT
    assert f["sunday_1800"].tolist() == [False, False, True, False, False, False]
    assert f["holiday_0400"].tolist() == [False, False, False, False, True, False]    # Tue after MLK 2027-01-18
    assert C.session_of(np.array([_ms(2027, 1, 18, 16)], np.int64)).tolist() == ["closed_weekday"]


def test_cash_minutes_and_agg_4h():
    # winter: cash 14:30-21:00 UTC -> 12-16 bar 90 min, 16-20 bar 240, 20-24 bar 60
    t = np.array([_ms(2026, 12, 15, 12), _ms(2026, 12, 15, 16), _ms(2026, 12, 15, 20), _ms(2026, 12, 19, 16)], np.int64)
    assert DA.cash_minutes(t).tolist() == [90, 240, 60, 0]
    ev = [datetime(2026, 12, 15, h, tzinfo=UTC) for h in (0, 1, 2, 3, 4, 5, 6)]
    b1 = pl.DataFrame({"event_ts": ev, "open": [1.0, 2, 3, 4, 5, 6, 7], "high": [2.0, 5, 3, 4, 6, 7, 8], "low": [0.5, 1, 2, 3, 4, 5, 6],
                       "close": [2.0, 3, 4, 4.5, 6, 7, 8], "known_ts": ev})
    a = DA.agg_4h(b1)
    assert a.height == 1 and a.row(0)[1:5] == (1.0, 5.0, 0.5, 4.5)


def test_two_part_and_holm():
    assert ST.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert ST.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts")
    h = ST.holm({"a": 0.01, "b": 0.04})
    assert abs(h["a"] - 0.02) < 1e-12 and abs(h["b"] - 0.04) < 1e-12
