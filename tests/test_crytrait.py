"""Offline tests for CRYTRAIT (no data files read)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.crytrait import common as C
from ai_trader.research.crytrait import data as D
from ai_trader.research.crytrait import run as R


def test_calendar_and_weekend():
    # 2026-07-01 (Wed) .. 2026-10-01: 92 days, 26 weekend days
    c = C.calendar_days(C.ms(2026, 7, 1), C.ms(2026, 10, 1))
    assert c == {"days": 92, "weekend": 26, "weekday": 66}
    assert C.is_weekend([C.ms(2026, 12, 26)])[0] and C.is_weekend([C.ms(2026, 12, 27, 23)])[0]
    assert not C.is_weekend([C.ms(2026, 12, 28)])[0]


def test_floor_rule():
    assert C.floor(30, 26) == 20          # ceil(0.75 x 26) = 20 < 30
    assert C.floor(30, 79) == 30          # the spec floor binds in-sample
    assert C.floor(120, 92) == 69


def test_wknd_ratio_values_and_floors():
    r = np.array([2.0, -2.0, 1.0, -1.0, 1.0, 1.0])
    wk = np.array([True, True, False, False, False, False])
    w = C.wknd_ratio(r, wk)
    assert w["w_sq"] == pytest.approx(math.log(4.0))
    assert w["w_abs"] == pytest.approx(2 * math.log(2.0))
    assert not np.isfinite(C.wknd_ratio(np.zeros(4), wk[:4])["w_sq"])
    assert not np.isfinite(C.wknd_ratio(r, np.zeros(6, bool))["w_abs"])


def _ar1(phi, n, rng):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_lo_mackinlay_iid_ar1_gap():
    rng = np.random.default_rng(1)
    n = 60_000
    st = np.zeros(n, bool)
    st[0] = True
    assert C.lo_mackinlay(rng.standard_normal(n), st, 6)["vr"] == pytest.approx(1.0, abs=0.03)
    x = _ar1(0.3, n, rng)
    v = C.lo_mackinlay(x, st, 6)
    assert v["vr"] == pytest.approx(C.vr_ar1(0.3, 6), abs=0.05)
    assert v["z_star"] > 5
    st2 = st.copy()
    st2[n // 2] = True
    g = C.lo_mackinlay(x, st2, 6)
    assert g["windows"] == v["windows"] - 5
    assert not np.isfinite(C.lo_mackinlay(np.ones(50), st[:50], 6)["vr"])
    assert not np.isfinite(C.lo_mackinlay(x[:10], st[:10], 6)["vr"])


def test_rule_logic():
    base = {"rho": 0.3, "boot": {"p_le_bar": 0.05, "p95": 0.4}, "fisher_lb": {"p_le_bar": 0.04}, "fisher_contra": {"ub95": 0.4}}
    assert C.rule(base, "TRT-WKND-COIN")["verdict"] == "supports"
    low = base | {"rho": 0.15}
    assert C.rule(low, "TRT-WKND-COIN")["verdict"] == "inconclusive"
    wide = base | {"boot": {"p_le_bar": 0.2, "p95": 0.4}}
    assert C.rule(wide, "TRT-WKND-COIN")["verdict"] == "inconclusive"
    con = {"rho": 0.0, "boot": {"p_le_bar": 0.9, "p95": 0.05}, "fisher_lb": {"p_le_bar": 0.9}, "fisher_contra": {"ub95": 0.08}}
    assert C.rule(con, "TRT-WKND-COIN")["verdict"] == "contradicts"
    assert C.rule(con, "TRT-VR-COIN")["verdict"] == "inconclusive"     # VR's contradiction bar is 0.05
    assert C.rule({"rho": None}, "TRT-VR-COIN")["verdict"] == "inconclusive"


def test_trait_test_persistent_and_null():
    rng = np.random.default_rng(2)
    n = 300
    X1, X2 = rng.standard_normal((n, 3)), rng.standard_normal((n, 3))
    tr = rng.standard_normal(n)
    b1 = tr + 0.5 * rng.standard_normal(n) + X1 @ [0.3, 0.1, 0.0]
    b2 = tr + 0.5 * rng.standard_normal(n) + X2 @ [0.3, 0.1, 0.0]
    t = C.trait_test(b1, X1, b2, X2, "TRT-WKND-COIN", reps=200, n_perm=200)
    assert t["verdict"] == "supports" and t["rho"] > 0.6
    z = C.trait_test(rng.standard_normal(n), X1, rng.standard_normal(n), X2, "TRT-WKND-COIN", reps=200, n_perm=200)
    assert z["verdict"] != "supports"


def _synthetic_daily(rng, n_coins=40, persistent=True):
    t = np.arange(C.ms(2024, 12, 1), C.ms(2026, 7, 1), C.DAY, dtype=np.int64)
    wk = C.is_weekend(t)
    rows = []
    for i in range(n_coins):
        m = math.exp(rng.normal(0, 0.4)) if persistent else 1.0
        sc = np.where(wk, m, 1.0) * 0.03 * math.exp(rng.normal(0, 0.5))
        r = rng.standard_t(5, len(t)) * sc
        r[0] = np.nan
        rows.append(pl.DataFrame({"sym": f"C{i:03d}", "t": t, "r": r, "turnover": np.exp(rng.normal(15, 1)) * np.ones(len(t)),
                                  "age_d": 200.0 + (t - t[0]) / C.DAY, "closed": i % 5 == 0}))
    return pl.concat(rows)


def test_wknd_table_and_quintile_read_on_synthetic_panel():
    rng = np.random.default_rng(3)
    P = _synthetic_daily(rng)
    h = C.D_HALVES["llm_in_sample"]
    fl = D.floors_daily(h)
    T = D.wknd_table(P, h, fl)
    assert T.height == 40
    t = R._test(T, "w_abs", "TRT-WKND-COIN", seed=5, n_perm=200)
    assert t["rho"] > 0.5
    # the all-day vol level would partial out part of the trait (why the weekday level is the control)
    t_all = C.trait_test(T["w_abs"].to_numpy(), D.X(T), T["w_abs_2"].to_numpy(), D.X(T, "_2"), "TRT-WKND-COIN", reps=100, n_perm=100)
    assert t_all["rho"] < t["rho"]
    q = R.quintile_read(T, "w_abs", "x")
    assert q["ratio_top"] > q["ratio_all"] > q["ratio_bottom"]
    small = R._test(T.head(5), "w_abs", "TRT-WKND-COIN", seed=5)
    assert small["verdict"] == "inconclusive" and small["rho"] is None


def test_vr_table_on_synthetic_panel():
    rng = np.random.default_rng(4)
    t = np.arange(C.ms(2025, 1, 1), C.ms(2026, 7, 1), C.H4, dtype=np.int64)
    rows = []
    for i in range(30):
        phi = rng.uniform(-0.1, 0.3)
        r = _ar1(phi, len(t), rng) * 0.01
        r[0] = np.nan
        r[500] = np.nan                     # a gap
        rows.append(pl.DataFrame({"sym": f"V{i:02d}", "t": t, "r": r, "turnover": np.full(len(t), 1e6 * (i + 1)), "age_d": 300.0 + (t - t[0]) / C.DAY,
                                  "member": np.arange(len(t)) % 7 == (i % 2) * 3, "closed": False}))
    P = pl.concat(rows)
    T = D.vr_table(P, C.V_HALVES["llm_in_sample"], 6, 120, 120, member_h1=True)
    assert T.height == 30
    t1 = R._test(T, "ln_vr", "TRT-VR-COIN", seed=7, n_perm=200)
    assert t1["rho"] > 0.5


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
