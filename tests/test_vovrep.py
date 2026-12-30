"""Offline tests for VOVREP (synthetic data only; no data files, no network)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.vovrep import common as C
from ai_trader.research.vovrep import data as D
from ai_trader.research.vovrep import run as R


def test_rule_and_two_part():
    ok = C.rule({"rho": 0.35, "boot": {"p_le_bar": 0.05, "p95": 0.5}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.5}})
    assert ok["pass"] and not ok["fail"] and ok["decisive_p"] == 0.05 and ok["decisive_p_analytic"] == 0.01
    low = C.rule({"rho": 0.29, "boot": {"p_le_bar": 0.01, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.01}, "fisher_contra": {"ub95": 0.4}})
    assert not low["pass"] and not low["fail"]
    bad = C.rule({"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.09}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.09}})
    assert bad["fail"] and not bad["pass"]
    half = C.rule({"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.09}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.11}})
    assert not half["fail"]                                    # both upper bounds must be below 0.1
    assert C.rule({"rho": None})["pass"] is False
    assert C.two_part(True, False, True, False) == ("supports", "supports", "supports")
    assert C.two_part(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert C.two_part(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert C.two_part(False, True, True, False)[2] == "contradicts"


def test_floors_and_constants():
    (a0, a1), (b0, b1) = C.A_HALVES["IS"]
    assert (C.a_floor(a0, a1), C.a_floor(b0, b1)) == (90, 90)
    (a0, a1), (b0, b1) = C.A_HALVES["HO"]
    assert (C.a_floor(a0, a1), C.a_floor(b0, b1)) == (69, 67)
    assert {"PAXGUSDT", "XAUTUSDT"} <= C.PEGGED
    assert C.TARGET == 0.3 and C.LB_BAR == 0.1 and C.CONTRA == 0.1


def test_half_table_daily_hand():
    H = pl.DataFrame({"sym": ["A"] * 4 + ["B"] * 2, "t": [0, C.DAY, 2 * C.DAY, 3 * C.DAY, 0, C.DAY], "r": [0.0, 0.02, -0.01, 0.03, 0.01, 0.01],
                      "s": [0.02] * 6, "valid": [True, True, True, False, True, True], "turnover": [1.0] * 6, "age_d": [10.0, 11, 12, 13, 5, 6],
                      "closed": [False] * 4 + [True] * 2})
    h = D.half_table_daily(H, 0, 4 * C.DAY)
    a = h.filter(pl.col("sym") == "A").row(0, named=True)
    r = np.array([0.0, 0.02, -0.01])
    assert a["n"] == 3
    assert a["b"] == pytest.approx(np.mean(np.log(r ** 2 / 0.02 ** 2 + 0.01)))
    assert a["b_level"] == pytest.approx(math.log((r ** 2).sum() / (3 * 0.02 ** 2)))
    assert a["age"] == pytest.approx(11.0)
    assert h.filter(pl.col("sym") == "B")["closed"][0] is True


def test_trait_test_detects_planted_trait():
    rng = np.random.default_rng(1)
    n = 300
    trait = rng.standard_normal(n)
    X1, X2 = rng.standard_normal((n, 3)), rng.standard_normal((n, 3))
    b1 = trait + 0.5 * rng.standard_normal(n) + X1 @ np.array([0.3, -0.2, 0.1])
    b2 = trait + 0.5 * rng.standard_normal(n) + X2 @ np.array([0.3, -0.2, 0.1])
    t = C.trait_test(b1, X1, b2, X2, reps=200, n_perm=200)
    assert t["rho"] > 0.6 and t["pass"] and not t["fail"]
    z = C.trait_test(rng.standard_normal(n), X1, rng.standard_normal(n), X2, reps=200, n_perm=200)
    assert abs(z["rho"]) < 0.2 and not z["pass"]
    small = C.trait_test(np.arange(8.0), np.ones((8, 1)), np.arange(8.0), np.ones((8, 1)), reps=20, n_perm=20)
    assert small.get("rho") is None and not small["pass"] and not small["fail"]


def test_holm_sidak_breakeven():
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04) and h["c"] is None
    assert C.sidak(0.01, 10) == pytest.approx(1 - 0.99 ** 10)
    j = pl.DataFrame({"b": np.arange(20.0), "b_2": np.r_[np.zeros(16), np.full(4, 1.0)]})
    be = R.breakeven(j)
    assert be["q"] == 4 and be["scale_top"] == pytest.approx(math.exp((1.0 - 0.2) / 2))
    assert be["matters"]


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")


def _hourly_bars(n_h: int, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = C.ms(2024, 1, 1)
    r = 0.01 * rng.standard_normal(n_h)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    return pl.DataFrame({"ts": t0 + np.arange(n_h, dtype=np.int64) * C.H1, "open": o, "high": np.maximum(o, c) * 1.001,
                         "low": np.minimum(o, c) * 0.999, "close": c, "qv": np.full(n_h, 1e5)})


def test_coin_daily_from_bars_synthetic():
    bars = _hourly_bars(24 * 80)
    d = D.coin_daily_from_bars(bars, "SYN", C.ms(2023, 12, 1), C.ms(2024, 3, 20))
    assert d.height > 0 and d["full"].all()
    t = int(d["t"][5])
    c = bars["close"].to_numpy()
    i = int((t - int(bars["ts"][0])) // C.H1)
    rv = float(np.sum(np.diff(np.log(c[i - 1:i + 24])) ** 2))
    assert float(d.filter(pl.col("t") == t)["rv"][0]) == pytest.approx(rv, rel=1e-10)
    assert float(d.filter(pl.col("t") == t)["qv"][0]) == pytest.approx(24 * 1e5)
    # a removed bar inside a day makes that day not full
    gap = bars.filter(pl.col("ts") != t + 5 * C.H1)
    d2 = D.coin_daily_from_bars(gap, "SYN", C.ms(2023, 12, 1), C.ms(2024, 3, 20))
    assert not bool(d2.filter(pl.col("t") == t)["full"][0])


def test_house_daily_bars_shift_and_validity():
    rng = np.random.default_rng(5)
    n = 200
    c = 100 * np.exp(np.cumsum(0.03 * rng.standard_normal(n)))
    bars = pl.DataFrame({"ts": C.ms(2024, 1, 1) + np.arange(n, dtype=np.int64) * C.DAY, "open": c, "high": c, "low": c, "close": c})
    s = D.house_daily_bars(bars)
    assert len(s["ev"]) > 100
    v = s["valid"]
    assert v.any() and not v[0]                                # the first row has no forecast
    assert np.all(np.isfinite(s["sig"][v])) and np.all(s["sig"][v] > 0)
    assert np.all(s["ct"][:-1] == s["ev"][1:])                  # daily bars close at the next open


def _synthetic_allperp(n_c: int = 80, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(C.ms(2024, 12, 1), C.ms(2026, 12, 29), C.DAY, dtype=np.int64)
    parts = []
    for j in range(n_c):
        nu = [3.0, 5.0, 30.0][j % 3]
        r = 0.03 * rng.standard_t(nu, len(t)) / math.sqrt(nu / (nu - 2))
        parts.append(pl.DataFrame({"sym": f"C{j:03d}", "t": t, "r": r, "s": np.full(len(t), 0.03), "valid": np.ones(len(t), bool),
                                   "turnover": np.full(len(t), 1e6 * (1 + j % 5)), "age_d": 100.0 + np.arange(len(t)) + 30 * j,
                                   "closed": j % 4 == 0, "pegged": False}))
    return pl.concat(parts)


def test_allperp_segment_runs_on_synthetic():
    H = _synthetic_allperp()
    out = R.allperp_segment(H, H, "HO", {"C000", "C001"}, 7)
    assert out["n_units"] == 80 and out["primary"]["rho"] is not None
    assert out["primary"]["rho"] > 0.3                         # a planted tail-shape trait persists in the daily b
    assert set(out["arms"]) >= {"closed", "surviving", "young_lt_180d", "not_in_trt_sigbias_units", "with_pegged", "disattenuated"}
    assert out["arms"]["disattenuated"]["split_half_rel"][0] is not None
    assert out["breakeven"]["n"] == 80


def _synthetic_bn(n_c: int = 40, seed: int = 12) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(C.ms(2021, 1, 1), C.ms(2026, 12, 27), C.DAY, dtype=np.int64)
    parts = []
    for j in range(n_c):
        g = 0.2 + 0.25 * (j % 6)
        s1 = np.full(len(t), 0.01)
        rv = 24 * s1 ** 2 * np.exp(g * rng.standard_normal(len(t)) - g * g / 2)
        parts.append(pl.DataFrame({"sym": f"B{j:03d}", "t": t, "s1": s1, "full": np.ones(len(t), bool), "rv": rv, "qv": np.full(len(t), 1e7),
                                   "n_h": np.arange(len(t)) * 24, "age_d": 500.0 + np.arange(len(t)), "first_ms": int(t[0]),
                                   "first_bn_ms": int(t[0]) - 400 * C.DAY, "launch_src": "first_bn1h_bar"}))
    return pl.concat(parts)


def test_bn_segment_runs_on_synthetic(monkeypatch):
    from ai_trader.research.vovrep import premise as P

    B = _synthetic_bn()
    monkeypatch.setattr(P, "_sigaud_daily", lambda: B.drop("first_bn_ms", "launch_src"))
    out = R.bn_segment(B, "HO", *C.BN_HO, 9)
    assert out["n_units"] == 40 and out["primary"]["rho"] is not None and out["primary"]["rho"] > 0.3
    assert out["arms"]["cross_venue"]["half1"]["coins"] == 40
    assert out["arms"]["first_bar_age"]["n"] == 40


def test_verdicts_block_rule(monkeypatch):
    import ai_trader.research.ledger as L
    import ai_trader.research.v1ccost.record as VR

    res = {"res_allperp.json": {"verdicts": {"IS": "inconclusive", "HO": "inconclusive", "overall": "inconclusive"}, "decisive_p": 0.5,
                                "decisive_p_analytic": 0.4},
           "res_bn.json": {"verdicts": {"IS": "supports", "HO": "supports", "overall": "supports"}, "decisive_p": 0.06, "decisive_p_analytic": 0.01}}
    monkeypatch.setattr(C, "load", lambda name: res[name])
    monkeypatch.setattr(C, "save", lambda name, obj: None)
    monkeypatch.setattr(L, "n_trials", lambda fam, root=None: 100)
    monkeypatch.setattr(L, "family_of", lambda fam, root=None: "FORECAST")
    monkeypatch.setattr(VR, "origin_ledger_root", lambda: None)
    v = R.verdicts()
    assert v["ids"]["REP-VOV-BN"]["holm"] == pytest.approx(0.12)
    assert v["ids"]["REP-VOV-BN"]["verdicts"]["overall"] == "inconclusive"     # Holm 0.12 >= 0.10
    res["res_bn.json"]["decisive_p"] = 0.04
    v = R.verdicts()
    assert v["ids"]["REP-VOV-BN"]["verdicts"]["overall"] == "supports"         # Holm 0.08 < 0.10
    assert v["ids"]["REP-VOV-ALLPERP"]["sidak"]["family"] == pytest.approx(1 - 0.5 ** 100)
