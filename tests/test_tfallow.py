"""TFALLOW offline tests (synthetic; no lake, no ext files)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.tfallow import common as C
from ai_trader.research.tfallow import data as DA
from ai_trader.research.tfallow import stats as ST


def test_et_clock_dst():
    # 16:00 ET close: 20:00 UTC in EDT, 21:00 UTC in EST; the bar closing 09:00 ET opens 12:00 / 13:00 UTC
    assert C.et_ms("2026-10-30", 16) == C.ms(2026, 10, 30, 20)
    assert C.et_ms("2026-11-02", 16) == C.ms(2026, 11, 2, 21)
    assert C.et_ms("2026-10-30", 9) - C.H1 == C.ms(2026, 10, 30, 12)
    assert C.close_hm("2026-11-27") == (13, 0) and C.close_hm("2026-11-25") == (16, 0)


def test_quarters_helpers():
    assert C.quarter_of("2026-12-21") == "2026Q4" and C.quarter_start("2026Q3") == "2026-07-01"
    days = np.array(["2001-01-02", "2001-03-30", "2001-04-02", "2001-06-29", "2001-07-02"])
    Q = DA.gt_quarters(days, "2001-01-01", "2002-01-01", trail=1, min_days=1)
    assert [q["q"] for q in Q] == ["2001Q2", "2001Q3"] and Q[0]["i0"] == 2 and Q[0]["i1"] == 4 and Q[0]["t0"] == 1


def test_perp_clock_close_of_previous_bar():
    t0 = C.ms(2026, 6, 1, 0)
    bars = pl.DataFrame({"t": [t0 + i * C.H1 for i in range(5)], "o": [1.0, 2, 3, 4, 5], "h": [1.0, 2, 3, 4, 5], "l": [1.0, 2, 3, 4, 4.5],
                         "c": [2.0, 3, 4, 5, 6]})
    k = DA.PerpClock(bars)
    assert k.at(t0 + 2 * C.H1) == 3.0            # close of the bar opening one hour earlier
    assert k.at(t0) is None
    assert k.window(t0, t0 + 5 * C.H1) == (5, 4)   # four flat bars (h == l)


def test_ols_and_wols_agree():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(80)
    y = 0.9 * x + 0.3 * rng.standard_normal(80)
    o = ST.ols(x, y)
    b, r2 = ST.wols(x, y, np.ones((1, 80)))
    assert abs(b[0] - o["b"]) < 1e-12 and abs(r2[0] - o["r2"]) < 1e-12
    bb, rr = ST.ols_rows(x, y[None, :])
    assert abs(bb[0] - o["b"]) < 1e-12 and abs(rr[0] - o["r2"]) < 1e-12


def test_sim_y_hits_population_r2():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(400) * 0.01
    Y = ST.sim_y(x, 1.0, 0.7, 400, rng)
    _, r2 = ST.ols_rows(x, Y)
    assert abs(np.mean(r2) - 0.7) < 0.05


def test_disc_rule_and_thresholds():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(150) * 0.01
    cal = ST.disc_cal(x, 0.9, n_cal=400, b_hat=1.0)
    assert cal["b_con_lo"] < 0.8 < cal["b_lo"] < 1.0 < cal["b_hi"] < 1.2 < cal["b_con_hi"]
    assert cal["r2_con"] < 0.4 < 0.6 < cal["r2_pass"] and 0 < cal["p_decisive"] <= 1
    assert ST.disc_rule(1.0, 0.95, cal) == (True, False)
    assert ST.disc_rule(0.5, 0.95, cal)[1] and ST.disc_rule(1.0, 0.1, cal)[1]
    assert ST.disc_rule(1.0, (0.6 + cal["r2_pass"]) / 2 if cal["r2_pass"] > 0.6 else 0.6, cal)[0] is False or cal["r2_pass"] <= 0.6


def test_disc_test_verdicts():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(120) * 0.01
    assert ST.disc_test(x, x + 0.001 * rng.standard_normal(120), n_boot=200)["verdict"] == "supports"
    assert ST.disc_test(x, 0.01 * rng.standard_normal(120), n_boot=200)["verdict"] == "contradicts"
    assert ST.disc_test(x[:10], x[:10], n_boot=50)["verdict"] == "inconclusive"


def test_residual_g_unit():
    g = np.array([0.01, -0.02, 0.015])
    r = ST.residual_g(g, g, np.array([0.01, 0.01, 0.01]))
    assert r["G_res"] == 0 and abs(r["G_etf"] - 6.5 * (g ** 2).sum() / 3e-4) < 1e-9
    assert abs(ST.allowance(4.0)["k2_H1"] - math.sqrt(2.0)) < 1e-12


def test_gt_series_and_test():
    a = np.ones(600) / C.CASH_HOURS * 3.0
    b = np.ones(600)
    Q = [{"q": f"q{i}", "i0": 252 + 10 * i, "i1": 262 + 10 * i, "t0": 10 * i} for i in range(30)]
    S = ST.gt_series(a, b, Q)
    assert np.allclose(S["G_next"], 3.0) and np.allclose(S["e_trail"], 0.0)
    rng = np.random.default_rng(4)
    et = 0.05 * rng.standard_normal(40)
    r = ST.gt_test(et, et + 0.3, bias=0.0)
    assert r["band_in"] and r["msle_trail"] < r["msle_exp"] and r["verdict"] == "supports"
    r2 = ST.gt_test(et + 0.6, et, bias=0.0)
    assert r2["verdict"] == "contradicts"
    assert ST.gt_test(et[:5], et[:5])["verdict"] == "inconclusive"


def test_guard_and_excluded():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(ValueError):
        DA.eqk_bars("SPYUSDT")


def test_later_refuses_before_read_date():
    from ai_trader.research.tfallow import later as L

    with pytest.raises(SystemExit):
        L.read(now=datetime(2027, 7, 5, 12, tzinfo=UTC))
