"""Offline tests for LQFOLLOW (AUD-LQMAP-MMR): no lake, no data/research reads."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.lqfollow import common as C
from ai_trader.research.lqfollow import hours as Hr
from ai_trader.research.lqfollow import maps as M


def _days(n_days=12, per=20):
    return np.repeat(np.arange(n_days), per)


def test_paired_diff_identical_is_immaterial_not_pass():
    day = _days()
    d = np.random.default_rng(1).normal(0.8, 1.5, len(day))
    r = C.paired_diff(d, day, d, day)
    assert abs(r["delta"]) < 1e-12 and not r["pass"] and r["fail"]


def test_paired_diff_shifts():
    day = _days()
    d = np.random.default_rng(2).normal(0.8, 1.5, len(day))
    up, down = C.paired_diff(d + 0.6, day, d, day), C.paired_diff(d - 0.6, day, d, day)
    assert up["pass"] and not up["fail"] and up["analytic"]["p"] < 0.05
    assert down["fail"] and not down["pass"]


def test_paired_diff_gates():
    day = _days(3, 20)
    d = np.zeros(len(day))
    r = C.paired_diff(d, day, d, day)
    assert not r["pass"] and not r["fail"] and r["delta"] is None


def test_paired_diff_material_margin():
    day = _days()
    d = np.random.default_rng(3).normal(0.8, 0.2, len(day))
    r = C.paired_diff(d + 0.05, day, d, day)
    assert r["lb95"] > 0 and not r["pass"] and r["fail"]


def test_proxy_and_cap():
    assert C.proxy_mmr(100.0) == pytest.approx(0.005)
    assert C.proxy_mmr(150.0) == pytest.approx(1 / 300)
    assert C.proxy_mmr(None) is None and C.proxy_mmr(float("nan")) is None
    assert C.capped_leverage(10.0) == (10.0, 10.0, 10.0)
    assert C.capped_leverage(75.0) == C.LEVERAGE


def test_version_args():
    assert M.version_args("flat", 0.02, 0.02, 25.0) == (0.005, C.LEVERAGE)
    assert M.version_args("own", 0.0067, 0.00667, 75.0) == (0.0067, C.LEVERAGE)
    assert M.version_args("own", None, 0.01, 50.0) is None
    assert M.version_args("proxy", 0.02, 0.02, 25.0) == (0.02, C.LEVERAGE)
    assert M.version_args("own_cap", 0.02, 0.02, 25.0) == (0.02, (10.0, 25.0, 25.0))


def test_same_bins():
    p = [("long", 0, 100.0, 5000.0), ("short", 0, 110.0, 3000.0)]
    assert M.same_bins(p, [("short", 0, 110.0, 3001.0), ("long", 0, 100.0, 5000.0)])
    assert not M.same_bins(p, [("long", 0, 100.1, 5000.0), ("short", 0, 110.0, 3000.0)])
    assert not M.same_bins(p, p[:1])


def test_parts():
    assert list(C.part_of([C.ms(2026, 12, 6), C.ms(2026, 12, 18, 23, 59), C.ms(2026, 12, 19), C.ms(2026, 12, 29)])) == ["A", "A", "B", ""]


def _hour_frame():
    rows = []
    for i in range(10):
        for ver in ("own", "flat"):
            ev = (i % 3 == 0) if ver == "own" else (i % 4 == 0)
            rows.append({"version": ver, "symbol": "X", "side": "long", "part": "A", "h": i * C.H1, "day": 0, "lev_group": "75x",
                         "event": ev, "le": math.log(0.002 + 0.0005 * i), "chg_own": True})
    return pl.DataFrame(rows)


def test_match_outcome_free_and_caliper():
    m = Hr.match(_hour_frame())
    assert set(m["version"].unique().to_list()) == {"own", "flat"}
    assert (m["dist"] <= C.CALIPER).all()
    assert m.filter(pl.col("version") == "own").height == 4 and m.filter(pl.col("version") == "flat").height == 3
    d = Hr.discordance(m, "own")["A"]
    assert d["both"] == 1 and d["only_v"] == 3 and d["only_flat"] == 2


def test_attach_d():
    m = pl.DataFrame({"version": ["own"], "symbol": ["X"], "side": ["long"], "part": ["A"], "h": [0], "hp": [C.H1], "day": [0],
                      "lev_group": ["75x"], "dist": [0.0]})
    y = pl.DataFrame({"symbol": ["X"], "h": [0], "side": ["long"], "usd": [9000.0]}).with_columns((pl.col("usd") / 1000).log1p().alias("Y"))
    out = Hr.attach_d(m, y)
    assert out["d"][0] == pytest.approx(math.log(10.0))


def test_symbol_rows_event_rule_and_skips():
    snaps = np.array([0], dtype=np.int64)
    pairs = pl.DataFrame({"snap": [0], "max_leverage": [75.0], "mmr_own": [0.0067], "chg_own": [True], "chg_proxy": [True], "chg_own_cap": [True],
                          "flat_exact": [True], "mmr_flat": [0.005], "mmr_proxy": [0.00667], "mmr_own_cap": [0.0067]})
    bins = pl.DataFrame({"version": ["flat", "own"], "snap": [0, 0], "side": ["long", "long"], "center": [95.0, 97.0]})
    hb = pl.DataFrame({"h": [C.H1 // 2, 2 * C.H1], "open": [100.0, 100.0], "high": [101.0, 101.0], "low": [96.5, 96.5], "ncov": [60, 60]})
    rows, skip = Hr.symbol_rows("X", snaps, pairs, bins, hb)
    ev = {(r["version"], r["side"]): r["event"] for r in rows}
    assert ev[("own", "long")] and not ev[("flat", "long")]
    assert skip["used"] == 1 and skip["no_map"] == 1


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_later_refuses_before_read_date():
    from ai_trader.research.lqfollow import later

    with pytest.raises(SystemExit):
        later.configure(now_ms=C.ms(2027, 3, 7, 23, 59))
