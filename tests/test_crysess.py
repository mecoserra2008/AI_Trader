"""Offline tests for CRYSESS (synthetic data only; no data files, no network)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.crysess import common as C
from ai_trader.research.crysess import data as D
from ai_trader.research.crysess import later as LT
from ai_trader.research.crysess import run as R


def test_open_bar_dst_and_holidays():
    L = C.labels([C.ms(2025, 3, 7, 14), C.ms(2025, 3, 10, 13), C.ms(2025, 3, 10, 14), C.ms(2025, 11, 3, 14), C.ms(2025, 1, 9, 14),
                  C.ms(2025, 4, 18, 13), C.ms(2027, 3, 26, 13), C.ms(2025, 6, 14, 13)])
    assert L["open"].tolist() == [True, True, False, True, False, False, False, False]
    assert L["et_hour"].tolist()[:4] == [9, 9, 10, 9]


def test_cash_bars_and_early_close():
    day = np.arange(C.ms(2025, 7, 3, 4), C.ms(2025, 7, 4, 4), C.H1, dtype=np.int64)   # an early close (13:00 ET)
    L = C.labels(day)
    assert L["et_hour"][L["cash"]].tolist() == [10, 11, 12]
    full = C.labels(np.arange(C.ms(2025, 7, 2, 4), C.ms(2025, 7, 3, 4), C.H1, dtype=np.int64))
    assert full["et_hour"][full["cash"]].tolist() == [10, 11, 12, 13, 14, 15]
    assert C.session_of([C.ms(2025, 7, 5, 15)])[0] == "weekend"


def test_session_equals_janrep_2026():
    from ai_trader.research.janrep.common import session_of

    h = np.arange(C.ms(2026, 3, 1), C.ms(2026, 4, 15), C.H1, dtype=np.int64)
    assert np.array_equal(C.session_of(h).astype(str), session_of(h).astype(str))


def test_eday_start():
    e = int(C.labels([C.ms(2025, 3, 10, 13)])["eday"][0])
    assert C.eday_start_ms(e) == C.ms(2025, 3, 10, 4)
    assert C.eday_start_ms(e - 3) == C.ms(2025, 3, 7, 5)


def _coin(d0: int, n_days: int, open_z=(2.0, -1.0, 3.0), base=0.5):
    ev = np.arange(d0, d0 + n_days * C.DAY, C.H1, dtype=np.int64)
    L = C.labels(ev)
    z = np.full(len(ev), base)
    k = int(L["open"].sum())
    z[L["open"]] = np.resize(np.array(open_z), k)
    return {"ev": ev, "ret": z * 0.01, "z": z, "valid": np.ones(len(ev), bool)}, L


def test_open_half_hand():
    d0 = C.ms(2025, 3, 10)
    s, L = _coin(d0, 3)
    dd, hh = D.coin_tables("A", s, {"W": (d0, d0 + 3 * C.DAY)})
    o = D.open_half(dd, hh, "W", d0, d0 + 3 * C.DAY).row(0, named=True)
    assert o["n_open"] == int(L["open"].sum())
    assert o["g"] == pytest.approx(np.mean(np.abs(s["z"][L["open"]])))
    assert o["other"] == pytest.approx(0.5)
    assert o["g_mon"] == pytest.approx(2.0)


def test_share_half_hand_and_floors():
    d0 = C.ms(2025, 3, 9)
    s, L = _coin(d0, 4)
    dd, _ = D.coin_tables("A", s, {"W": (d0, d0 + 4 * C.DAY)})
    sh = D.share_half(dd, d0, d0 + 4 * C.DAY).row(0, named=True)
    full = dd.filter((pl.col("day_n") == 24) & (pl.col("d_lo") >= d0) & (pl.col("d_hi") <= d0 + 4 * C.DAY))
    assert sh["n_days"] == full.height
    assert sh["u"] == pytest.approx(float((full["cash_r2"] / full["day_r2"]).mean()))
    assert 0 < sh["u"] < 1


def test_rule_two_part_holm():
    ok = C.rule({"rho": 0.25, "boot": {"p_le_bar": 0.05, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.02}, "fisher_contra": {"ub95": 0.4}})
    assert ok["pass"] and not ok["fail"] and ok["decisive_p"] == 0.05 and ok["decisive_p_analytic"] == 0.02
    assert not C.rule({"rho": 0.19, "boot": {"p_le_bar": 0.01, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.4}})["pass"]
    assert C.rule({"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.09}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.09}})["fail"]
    assert not C.rule({"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.09}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.11}})["fail"]
    assert C.rule({"rho": None})["pass"] is False
    assert C.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_part(True, False, False, True)[2] == "contradicts"
    h = C.holm({"a": 0.04, "b": 0.03})
    assert h["b"] == pytest.approx(0.06) and h["a"] == pytest.approx(0.06)


def test_trait_test_planted_and_null():
    rng = np.random.default_rng(3)
    n = 400
    tr = rng.standard_normal(n)
    X1, X2 = rng.standard_normal((n, 4)), rng.standard_normal((n, 4))
    on = C.trait_test(tr + rng.standard_normal(n) + X1[:, 0], X1, tr + rng.standard_normal(n) + X2[:, 0], X2, reps=200, n_perm=200)
    off = C.trait_test(rng.standard_normal(n), X1, rng.standard_normal(n), X2, reps=200, n_perm=200)
    assert on["pass"] and on["rho"] > 0.3
    assert not off["pass"]


def test_breakeven_reads():
    n = 50
    g = np.linspace(0.8, 1.6, n)
    j = pl.DataFrame({"g": g, "g_2": g, "other": np.full(n, 0.7), "other_2": np.full(n, 0.7), "u": np.linspace(0.2, 0.4, n), "u_2": np.linspace(0.2, 0.4, n)})
    bo = R.breakeven_open(j)
    assert bo["excess"]["top_minus_pooled"] == pytest.approx(g[-10:].mean() - g.mean())
    assert bo["raw_g"]["top_minus_pooled"] == pytest.approx(bo["excess"]["top_minus_pooled"])
    assert bo["matters"] is False
    bs = R.breakeven_share(j)
    assert bs["scale_top"] > 1 > bs["scale_bottom"]
    assert bs["stop_move_top_sigma"] == pytest.approx(4 * (bs["scale_top"] - 1))


def test_power_trait_monotone():
    assert C.power_trait(0.1, 400, 4) < C.power_trait(0.25, 400, 4) < C.power_trait(0.4, 400, 4)
    assert C.power_trait(0.2, 400, 4) == pytest.approx(0.5, abs=0.02)


def test_guard_and_constants():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    assert C.TARGET == 0.2 and C.LB_BAR == 0.1 and C.CONTRA == 0.1
    assert {"PAXGUSDT", "XAUTUSDT"} <= C.PEGGED
    assert "2025-01-09" in C.HOLIDAYS and "2027-06-18" in C.HOLIDAYS


def test_later_refuses_before_read_date(monkeypatch):
    monkeypatch.setattr(C, "gate", lambda: {"pins": {}})
    monkeypatch.setattr(LT, "_now_ms", lambda: C.ms(2027, 7, 5))
    with pytest.raises(SystemExit):
        LT.read()
