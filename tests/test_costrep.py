"""COSTREP offline tests: minute proxies, agreement statistics, the tick rule and the guard (no lake, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from ai_trader.research.costrep import common as C


def _arr(n=200, mid=100.0, spread=2.0, depth=1e6):
    a = {"mid": np.full(n, mid), "low": np.full(n, mid * (1 - 1e-4)), "high": np.full(n, mid * (1 + 1e-4)), "spread": np.full(n, spread),
         "db25": np.full(n, depth), "da25": np.full(n, depth), "book_cov": np.ones(n)}
    a["present"] = np.isfinite(a["mid"])
    a["usable"] = C.minute_usable(a["mid"], a["spread"], a["book_cov"])
    return a


def test_parts_and_minute_index():
    assert list(C.part_of([C.ms(C.SPLIT) - 1, C.ms(C.SPLIT)])) == ["A", "B"]
    assert C.minute_index([C.ms(C.DAY0) + 120_000])[0] == 2


def test_taker_proxy_is_half_spread_plus_walk():
    a = _arr(10, spread=4.0, depth=1e5)
    v = C.taker_proxy(a["spread"], a["da25"], a["db25"], np.array([3]), np.array([100.0]))
    assert v[0] == pytest.approx(2.0 + 12.5 * 100 / 1e5)
    assert np.isnan(C.taker_proxy(a["spread"], a["da25"], a["db25"], np.array([50]), np.array([100.0]))[0])


def test_peg_fills_when_low_trades_through():
    a = _arr(60, mid=100.0, spread=2.0)
    a["low"][:] = 100.0                                   # no print below the bid ...
    a["low"][12] = 99.9                                   # ... until minute 12
    out = C.peg_proxy(a, np.array([10]), np.array([0.01]), np.array([100.0]), 3.5)
    assert out["filled_buy"][0]
    assert out["cost_buy"][0] == pytest.approx(1e4 * np.log(99.99 / 100.0))   # bid = 100 (1 - 1 bp) on the 0.01 grid
    assert not out["filled_sell"][0]                       # high never above the ask: chase + fee gap
    assert out["cost_sell"][0] == pytest.approx(1.0 + 12.5 * 100 / 1e6 + 3.5, rel=1e-6)


def test_peg_needs_coverage():
    a = _arr(60)
    a["mid"][12:20] = np.nan
    a["present"] = np.isfinite(a["mid"])
    a["usable"] = C.minute_usable(a["mid"], a["spread"], a["book_cov"])
    out = C.peg_proxy(a, np.array([10]), np.array([0.01]), np.array([100.0]), 3.5)
    assert not out["ok"][0] and np.isnan(out["cost_buy"][0])


def test_sigma_minutes_known_before_minute():
    rng = np.random.default_rng(1)
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, 200)))
    u = np.ones(200, bool)
    s = C.sigma_1h_minutes(mid, u)
    r = np.diff(np.log(mid)) * 1e4                         # r[k-1] = minute k's return
    k = 150
    assert s[k] == pytest.approx(np.sqrt(np.mean(r[k - 61:k - 1] ** 2) * 60))
    assert np.isnan(s[10])


def test_stop_trigger_and_censoring():
    a = _arr(400, mid=100.0, spread=2.0)
    a["low"][50] = 98.0                                    # a 2 % wick in minute 50
    st = C.stop_proxy(a, np.array([10]), np.array([100.0]), np.array([100.0]), ks=(1.0,))
    long_ = st["side"] == 1
    assert st["j"][long_][0] == 50
    assert np.isfinite(st["slip"][long_][0])
    b = _arr(400)
    b["low"][50] = 98.0
    b["mid"][30] = np.nan                                  # a missing minute before the wick censors the search
    b["present"] = np.isfinite(b["mid"])
    b["usable"] = C.minute_usable(b["mid"], b["spread"], b["book_cov"])
    st2 = C.stop_proxy(b, np.array([10]), np.array([100.0]), np.array([100.0]), ks=(1.0,))
    assert st2["j"][st2["side"] == 1][0] == -1


def test_agreement_rules():
    x = np.linspace(0.2, 9, 60)
    ok = C.agreement(x + 0.05, x, "mae", 0.5, reps=500)
    assert ok["pass_point"] and not ok["fail_flag"] and ok["p_boot"] < 0.01 and ok["p_analytic"] < 0.01
    bad = C.agreement(x + 1.0, x, "mae", 0.5, reps=500)
    assert not bad["pass_point"] and bad["fail_flag"]
    parts = {"A": ok, "B": ok}
    assert C.arm_rule(parts, 0.001) == "supports"
    assert C.arm_rule({"A": ok, "B": bad}, 0.5) == "contradicts"


def test_mare_floor_and_fisher():
    assert C.level_stat([3.0], [0.0], "mare")[0] == pytest.approx(0.6)
    assert C.fisher_p_gt(0.85, 100, 0.85) == pytest.approx(0.5)
    assert C.fisher_p_gt(0.99, 100, 0.85) < 1e-6


def test_tick_rule():
    assert C.tick_from_prices([100.01, 100.02, 100.05]) == pytest.approx(0.01)
    assert C.tick_from_prices([0.00001234, 0.00001235]) == pytest.approx(1e-8)
    assert np.isnan(C.tick_from_prices([1.0]))


def test_guard_refuses_lake_config_and_costaud(tmp_path):
    for p in (C.ROOT / "data" / "lake" / "x.parquet", C.ROOT / "config" / "x.yaml", C.ROOT / "data" / "research" / "costaud" / "x"):
        with pytest.raises(PermissionError):
            C.guard(p)
    assert C.guard(tmp_path / "ok.json").parent.is_dir()


def test_holm_and_sidak():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h == {"a": 0.03, "b": 0.08, "c": 0.5}
    assert C.sidak(0.001, 1000) == pytest.approx(1 - 0.999 ** 1000)
