"""Offline tests for XVLEG (IDEATION-12 programme 3): leg identities, minute alignment, spike windows, consensus differences,
the entry markout and deferral saving on a synthetic tape, the TradFi trait rule and the later read's date guard."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from ai_trader.research.xvleg import common as C


def test_ps_legs_signs_and_closure():
    L = C.ps_legs([2.0, -2.0], [100.0, 100.0], [99.99, 100.01], [100.0, 100.0], [100.0, 100.0])
    assert (L["C_perp"] > 0).all()
    assert np.allclose(L["closure"], L["C_perp"] + L["C_spot"])
    b0 = np.log(100.0) - np.log(100.0)
    b1 = np.log(99.99) - np.log(100.0)
    assert np.isclose(L["closure"][0], 1e4 * (b0 - b1))


def test_rel_legs_reference_cancels():
    R = C.ps_rel_legs([3.0], [100.0], [101.0], [100.0], [100.5], [50.0], [50.5])
    A = C.ps_legs([3.0], [100.0], [101.0], [100.0], [100.5])
    assert np.isclose(R["closure"][0], A["closure"][0])
    R2 = C.ps_rel_legs([3.0], [100.0], [101.0], [100.0], [101.0], [50.0], [50.5])
    assert abs(R2["C_perp_rel"][0]) < 1e-9 and abs(R2["C_spot_rel"][0]) < 1e-9


def test_missing_and_nonpositive_give_nan():
    assert np.isnan(C.ps_legs([1.0], [np.nan], [1.0], [1.0], [1.0])["C_perp"][0])
    assert np.isnan(C.ps_rel_legs([1.0], [1.0], [1.0], [1.0], [1.0], [0.0], [1.0])["C_perp_rel"][0])


def test_tau0():
    t = np.array([0, 57_000, 59_000, 60_000, 117_000], np.int64)
    assert C.tau0(t).tolist() == [60_000, 60_000, 120_000, 120_000, 120_000]


def test_perp_share():
    assert C.perp_share([1.0], [2.0])["S"] is None
    assert C.perp_share([1.0, 3.0], [2.5, 5.0])["S"] == pytest.approx(4.0 / 7.5)


def test_window_end():
    b = np.full(100, np.nan)
    b[10], b[11:15], b[15] = 20.0, 18.0, 1.0
    assert C.window_end(10, 20.0, 1.0, b) == 15
    assert C.window_end(10, 20.0, 1.0, np.r_[b[:11], np.full(89, np.nan)]) == 70
    # negative excursion closes when b rises back above med - thr / 2
    c = np.zeros(80)
    c[5] = -12.0
    c[6] = -9.0
    c[7] = -1.0
    assert C.window_end(5, -12.0, 1.0, c) == 7


def test_adverse_and_consensus():
    assert C.adverse(1, -6.0) and C.adverse(-1, 6.0) and not C.adverse(1, 6.0) and not C.adverse(-1, -6.0)
    d, n = C.cons_diff(np.array([[1.0, 2.0, np.nan, 5.0]]), np.array([[0.0, 1.0, 3.0, np.nan]]))
    assert np.isnan(d[0]) and n[0] == 2
    d, _ = C.cons_diff(np.array([[1.0, 2.0, 3.0]]), np.array([[0.0, 1.0, 2.0]]))
    assert d[0] == 1.0


def test_power_and_empty_rule():
    assert C.power_mean(2.0, 0.3, 0.5, 1.0) > C.power_mean(1.2, 0.3, 0.5, 1.0)
    assert C.power_trait(0.8, 14) > C.power_trait(0.5, 14)
    r = C.seg_rule([], [], 0.5, 1.0, 1)
    assert not r["pass"] and not r["contra"]


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")


def test_legs_frame_synthetic():
    from ai_trader.research.xvleg import legs3s as L3

    n = 4
    P = {"pair": ["BTCUSDT"] * n, "ms": np.arange(n, dtype=np.int64) * 1000, "exc_bp": np.array([2.0, -2.0, 3.0, -3.0]), "R": np.ones(n),
         "z": np.ones(n), "part": ["A", "A", "B", "B"], "tau0": np.zeros(n, np.int64), "day": np.zeros(n, np.int64)}
    for c in L3.IDX_COLS:
        P[f"p_{c}"] = np.full(n, 100.0)
        P[f"s_{c}"] = np.full(n, 100.0)
    for c in ["t0"] + [f"t{h}" for h in C.LEG_H] + ["pt0"] + [f"pt{h}" for h in C.LEG_H]:
        P[f"bn_{c}"] = np.full(n, 50.0)
    P["p_j_60"] = np.array([99.99, 100.01, 99.99, 100.01])     # perp moves 1 bp toward spot on every event
    P["bn_t60"] = np.full(n, 50.0)
    L = L3.legs_frame(pl.DataFrame(P))
    assert np.allclose(L["C_perp_rel_60"].to_numpy(), [1.00005, 0.99995, 1.00005, 0.99995], atol=1e-4)
    assert np.allclose((L["C_perp_rel_60"] + L["C_spot_rel_60"]).to_numpy(), L["closure_tau_60"].to_numpy())


def test_entry_markout_and_saving_synthetic():
    from ai_trader.research.xvleg import entry as EN

    n = 200
    G = {"BTC": {"mid_by": np.full(n, 100.0)}}
    for k in ("bn", *C.VENUES_XV7):
        G["BTC"][k] = np.zeros(n)
    for k in C.CONSENSUS_VENUES:                 # consensus rises 2 bp relative to Bybit after minute 50 (Bybit falls relative)
        G["BTC"][k][51:] = 2.0
    D = pl.DataFrame({"coin": ["BTC", "BTC"], "t": [0, 0], "bm": [50, 50], "side": [1, -1], "part": ["A", "A"], "day": [0, 0],
                      "cls": ["adverse", "outside"], "end_adv": [52, 0], "adv_pass": [True, False], "adv_fail": [False, False]})
    M = EN.markouts(D, G)
    # buy: Bybit falls 2 bp relative to the consensus -> y = side x (m0 - m1) = -2; sell: +2
    assert M["y_60"].to_list() == [-2.0, 2.0]
    # the buy deferred to minute 52 saves 2 bp (its entry price fell relative); the outside sell is not deferred
    assert M["saving"][0] == 2.0 and np.isnan(M["saving"][1])


def test_trait_rule_synthetic():
    from ai_trader.research.xvleg import basisctr as BC

    rng = np.random.default_rng(0)
    rows = []
    for k in range(12):
        c = float(k)
        for p in ("A", "B"):
            for h in range(120):
                rows.append({"symbol": f"S{k}", "part": p, "basis_bp": c + 0.1 * rng.standard_normal()})
    r = BC.trait(pl.DataFrame(rows), seed=1)
    assert r["verdict"] == "supports" and r["rho"] > 0.99
    small = BC.trait(pl.DataFrame(rows).filter(pl.col("symbol").is_in(["S0", "S1"])), seed=1)
    assert small["verdict"] == "inconclusive"


def test_later_refuses_before_date():
    from ai_trader.research.xvleg import later

    with pytest.raises(SystemExit):
        later._check(date(2027, 1, 15))


def test_later_pins_match_sources():
    from ai_trader.research.xvleg import later

    assert later.pins() == later.PINS
