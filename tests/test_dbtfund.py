"""Offline tests for DBTFUND (no lake, no data files)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ai_trader.research.dbtfund import common as C
from ai_trader.research.dbtfund import later as L


def test_build_f8_sums_and_alignment():
    t0 = C.ms(2026, 1, 1)
    t1 = t0 + np.arange(48, dtype=np.int64) * C.H1
    v1 = np.arange(48, dtype=float)
    T, F, cnt = C.build_f8(t1, v1)
    # the first complete window [00:00, 08:00) closes at 08:00; values are sums of the eight prints before T
    assert T.tolist() == [t0 + 8 * C.H1, t0 + 16 * C.H1, t0 + 24 * C.H1, t0 + 32 * C.H1, t0 + 40 * C.H1, t0 + 48 * C.H1]
    assert F[0] == sum(range(8)) and F[-1] == sum(range(40, 48))
    assert cnt["dropped_grid"] == 0
    # t_end caps the grid
    assert C.build_f8(t1, v1, t0 + 16 * C.H1)[0].tolist() == [t0 + 8 * C.H1, t0 + 16 * C.H1]


def test_build_f8_drops_incomplete_windows():
    t0 = C.ms(2026, 1, 1)
    t1 = t0 + np.arange(24, dtype=np.int64) * C.H1
    v1 = np.ones(24)
    v1[12] = np.nan
    T, F, cnt = C.build_f8(np.delete(t1, 3), np.delete(v1, 3))
    assert T.tolist() == [t0 + 24 * C.H1]
    assert cnt["dropped_grid"] == 2
    assert C.build_f8(np.array([], np.int64), np.array([]))[0].size == 0


def test_rolling8_matches_lake_alignment():
    t0 = C.ms(2026, 1, 1)
    t1 = t0 + np.arange(20, dtype=np.int64) * C.H1
    v1 = np.arange(20, dtype=float)
    r = C.rolling8_from_1h(t1, v1, np.array([t0 + 7 * C.H1, t0 + 6 * C.H1]))
    assert r[0] == sum(range(8)) and np.isnan(r[1])


def test_segments():
    t = np.array([C.ms(2019, 12, 31), C.ms(2020, 1, 1), C.ms(2026, 6, 28), C.ms(2026, 6, 28, 8), C.CUT, C.ms(2026, 12, 26, 16), C.ms(2026, 12, 27)])
    assert C.fcap_segment(t).tolist() == ["", "IS", "IS", "", "HO", "HO", ""]
    t = np.array([C.CUT - C.WEEK, C.CUT - C.WEEK + C.DAY, C.CUT, C.ms(2026, 12, 22), C.ms(2026, 12, 23)])
    assert C.fread_segment(t).tolist() == ["IS", "", "HO", "HO", ""]
    t = np.array([C.ms(2027, 1, 3), C.ms(2027, 1, 4), C.ms(2027, 6, 30), C.ms(2027, 7, 1)])
    assert L.fread_l_segment(t).tolist() == ["", "HO", "HO", ""]


def test_week_boot_direction_and_bounds():
    rng = np.random.default_rng(1)
    t = C.ms(2025, 1, 6) + np.arange(600, dtype=np.int64) * C.H8
    up = C.week_boot(0.01 + rng.normal(0, 0.01, 600), t)
    assert up["p_gt"] < 0.01 and up["lb95"] > 0 and up["weeks"] == 29
    down = C.week_boot(-0.01 + rng.normal(0, 0.01, 600), t)
    assert down["p_gt"] > 0.99 and down["ub95"] < 0
    assert C.week_boot(np.array([1.0, 2.0]), t[:2])["p_gt"] is None


def test_fcap_part_rule():
    ok = C.fcap_part({"p_gt": 0.01}, {"mean": 0.002, "p_gt": 0.03, "ub95": 0.004})
    assert ok["pass"] and ok["decisive_p"] == 0.03 and not ok["contra"]
    assert not C.fcap_part({"p_gt": 0.06}, {"mean": 0.002, "p_gt": 0.001, "ub95": 0.004})["pass"]
    assert C.fcap_part({"p_gt": 0.99}, {"mean": -0.002, "p_gt": 0.99, "ub95": -0.0001})["contra"]
    assert not C.fcap_part({"p_gt": None}, {"mean": 0.1, "p_gt": 0.001, "ub95": 0.2})["pass"]


def test_fread_part_rule():
    thr = math.log(0.8)
    assert C.fread_part({"n": 50, "median": thr - 0.5, "p_reg": 0.01, "lb95": thr - 1})["pass"]
    assert not C.fread_part({"n": 50, "median": thr - 0.5, "p_reg": 0.06, "lb95": thr - 1})["pass"]
    assert C.fread_part({"n": 50, "median": 0.1, "p_reg": 0.9, "lb95": thr + 0.01})["contra"]
    r = C.fread_part({"n": 29, "median": -5.0, "p_reg": 0.001, "lb95": 1.0})
    assert not r["pass"] and not r["contra"]
    assert C.fread_part({"n": 50, "median": -np.inf, "p_reg": 0.001, "lb95": -np.inf})["ratio_median"] == 0.0


def test_std_and_one_read_verdicts():
    assert C.std_verdict(True, False, True, False) == ("supports", "supports", "supports")
    assert C.std_verdict(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.std_verdict(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert C.std_verdict(False, True, False, False)[2] == "contradicts"
    assert C.one_read_verdict({"pass": True, "contra": False}, True) == "supports"
    assert C.one_read_verdict({"pass": True, "contra": False}, False) == "inconclusive"
    assert C.one_read_verdict({"pass": False, "contra": True}, True) == "contradicts"


def test_guard_and_gate(tmp_path, monkeypatch):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    monkeypatch.setattr(C, "OUT", tmp_path / "data" / "research" / "dbtfund")
    with pytest.raises(SystemExit):
        C.gate()


def test_later_refuses_before_read_date():
    for fn in (L.fcap_l, L.fread_l):
        with pytest.raises(SystemExit, match="refuse"):
            fn(now_ms=C.ms(2027, 7, 7, 23))


def test_later_pins_match_code():
    from ai_trader.research.dbtfund.premise import pins

    assert L.PINS, "later.PINS must be filled at the premise commit"
    assert pins() == L.PINS


def test_windows_and_constants():
    assert C.REFITS[0] == C.ms(2020, 1, 1) and C.REFITS[-1] == C.ms(2026, 10, 1) and len(C.REFITS) == 28
    assert C.FCAP_HO[1] + 72 * C.H1 == C.T_END
    assert C.FREAD_HO_LAST + C.WEEK <= C.T_END
    assert C.FCAP_L[1] + 72 * C.H1 == C.FCAP_L_TEND and C.FREAD_L[1] + C.WEEK == C.FREAD_L_TEND
    assert C.LATER_READ >= C.FREAD_L_TEND + C.DAY
