"""DISCX offline tests (synthetic; no lake, no ext files)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research.discx import common as C
from ai_trader.research.discx import data as DA
from ai_trader.research.discx import stats as ST


def _days(n: int, start: str = "2025-01-02") -> list[str]:
    from ai_trader.research.tflong import common as TC

    return TC.nyse_days(start, C.add_days(start, 3 * n))[:n]


def test_et_clock_dst():
    # 16:00 ET = 20:00 UTC (EDT) / 21:00 UTC (EST); the futures price at 09:00 ET is the close of the bar opening 08:00 ET
    assert C.et_ms("2025-10-31", 16) == C.ms(2025, 10, 31, 20)
    assert C.et_ms("2025-11-03", 16) == C.ms(2025, 11, 3, 21)
    assert C.et_ms("2025-11-03", 9) - C.H1 == C.ms(2025, 11, 3, 13)
    assert C.seg_of("2025-06-30") == "Y1" and C.seg_of("2025-07-01") == "Y2" and C.seg_of("2026-12-22") == "HO" and C.seg_of("2027-01-04") is None


def test_globex_hours():
    # Friday 16:00 ET open, Friday 17:00 ET closed, Saturday closed, Sunday 17:00 closed, Sunday 18:00 open, Tuesday 17:00 halt
    t = [C.et_ms("2025-03-07", 16), C.et_ms("2025-03-07", 17), C.et_ms("2025-03-08", 12), C.et_ms("2025-03-09", 17), C.et_ms("2025-03-09", 18),
         C.et_ms("2025-03-11", 17), C.et_ms("2025-03-11", 3)]
    assert DA.globex_open(t).tolist() == [True, False, False, False, True, False, True]


def _fut_frame(ts: list[int], closes: list[float]) -> pl.DataFrame:
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    return pl.DataFrame({"t": np.asarray(ts, np.int64), "open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c})


def test_fut_flags_and_clock():
    # hourly bars over 2025-03-03 (a normal Monday) .. 2025-03-04; a defect bar on 03-04 removes that trade date
    t0 = C.et_ms("2025-03-02", 18)
    ts = [t0 + i * C.H1 for i in range(40)]
    ts = [t for t in ts if DA.globex_open([t])[0]]
    cl = [100.0 + 0.01 * i for i in range(len(ts))]
    d = _fut_frame(ts, cl)
    fl = DA.fut_flags(d)
    assert not fl["remove"].any()
    clk = DA.FutClock(d, fl)
    t9 = C.et_ms("2025-03-03", 9)
    i8 = ts.index(t9 - C.H1)
    assert clk.at(t9) == pytest.approx(cl[i8])
    nw, ne = clk.window(C.et_ms("2025-03-03", 9), C.et_ms("2025-03-03", 12))
    assert (nw, ne) == (3, 3)
    # inject a defect (open 1 % away from the previous close, one hour after it) on trade date 2025-03-04
    j = ts.index(C.et_ms("2025-03-04", 2))
    o = d["open"].to_numpy().copy()
    o[j] = cl[j - 1] * 1.01
    d2 = d.with_columns(pl.Series("open", o))
    fl2 = DA.fut_flags(d2)
    assert fl2["defect"].sum() == 1 and "2025-03-04" in set(fl2["td"][fl2["remove"]])
    assert not fl2["remove"][ts.index(C.et_ms("2025-03-03", 8))]


def test_fut_flags_expiry_week_and_17h():
    # 2025-03-17 .. 21 is the March 2025 expiry week (third Friday 03-21); a 17:00 ET bar is removed wherever it appears
    ts = [C.et_ms("2025-03-12", 10), C.et_ms("2025-03-12", 17), C.et_ms("2025-03-18", 10)]
    fl = DA.fut_flags(_fut_frame(ts, [1.0, 1.0, 1.0]))
    assert fl["remove"].tolist() == [False, True, True] and fl["expiry"].tolist() == [False, False, True]
    assert "2027-03-17" in DA.expiry_weeks([2027]) and "2027-06-18" in DA.expiry_weeks([2027])


def test_day_and_week_index():
    idx, days = DA.day_index(["2025-01-03", "2025-01-02", "2025-01-03"])
    assert days == ["2025-01-02", "2025-01-03"] and idx.tolist() == [1, 0, 1]
    im, it, weeks = ST.week_index(["a", "b"], ["b", "c", "a"])
    assert weeks == ["a", "b", "c"] and im.tolist() == [0, 1] and it.tolist() == [1, 2, 0]


def test_bootstrap_helpers():
    b = np.array([0.1, 0.2, 0.3, 0.4])
    assert C.p_le(b, 0.2) == pytest.approx(3 / 5) and C.p_ge(b, 0.35) == pytest.approx(2 / 5)
    w = C.iid_counts(7, 50, 1)
    assert w.shape == (50, 7) and (w.sum(axis=1) == 7).all()
    w2 = C.day_counts(30, 20, 2)
    assert w2.shape == (20, 30) and (w2.sum(axis=1) == 30).all()
    assert C.holm({"a": 0.01, "b": 0.04, "c": None}) == {"a": 0.02, "b": 0.04}
    assert C.sidak(0.01, 1) == pytest.approx(0.01)


def test_sim_y_day_hits_population_r2():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(300), 2)
    x = rng.standard_normal(600) * 0.01
    Y = ST.sim_y_day(x, days, 1.0, 0.8, 300, rng, 0.8)
    _, r2 = ST.ols_rows(x, Y)
    assert abs(np.mean(r2) - 0.8) < 0.05


def test_disc_rules_ordered_and_verdicts():
    rng = np.random.default_rng(2)
    n = 160
    ds = [d for d in _days(n // 2) for _ in range(2)]
    f = rng.standard_normal(n) * 0.01
    di, _ = DA.day_index(ds)
    cal = ST.disc_cal(f, di, 0.95, 0.5, b_hat=1.0, n_cal=400)
    assert cal["b_con_lo"] < 0.85 < cal["b_lo"] < 1.0 < cal["b_hi"] < 1.15 < cal["b_con_hi"]
    assert cal["r2_con"] < 0.70 < cal["r2_pass"] and 0 < cal["p_decisive"] <= 1
    assert ST.disc_rule_cal(1.0, 0.95, cal) == (True, False)
    assert ST.disc_rule_cal(0.6, 0.95, cal)[1] and ST.disc_rule_cal(1.0, 0.3, cal)[1]
    assert ST.disc_rule(0.9, 1.1, 0.75, 0.9) == (True, False) and ST.disc_rule(0.6, 0.8, 0.9, 0.95)[1] and ST.disc_rule(0.9, 1.1, 0.5, 0.65)[1]
    oc = rng.standard_normal(n) * 0.01
    r = ST.disc_seg(f, f + 0.001 * rng.standard_normal(n), oc, ds, 0.5, n_boot=200, n_cal=300)
    assert r["verdict"] == "supports" and r["n_days"] == n // 2 and r["residual"]["G_res"] < 0.1
    assert ST.disc_seg(f, 0.01 * rng.standard_normal(n), oc, ds, 0.5, n_boot=200, n_cal=300)["verdict"] == "contradicts"
    assert ST.disc_seg(f[:20], f[:20], oc[:20], ds[:20], 0.5, n_boot=50)["verdict"] == "inconclusive"
    assert ST.two_year("supports", "supports") == "supports" and ST.two_year("supports", "contradicts") == "contradicts"
    assert ST.two_year("supports", "inconclusive") == "inconclusive"


def test_residual_units():
    g = np.array([0.01, -0.02, 0.005, 0.0])
    f = np.array([0.01, -0.02, 0.0, 0.0])
    oc = np.array([0.01, 0.01, 0.01, 0.01])
    r = ST.residual(g, f, oc, np.arange(4), 4)
    assert r["G_res"] == pytest.approx(6.5 * 0.005 ** 2 / (4 * 1e-4)) and r["G_etf"] == pytest.approx(6.5 * (0.01 ** 2 + 0.02 ** 2 + 0.005 ** 2) / 4e-4)
    assert ST.allowance(4.0)["k2_H1"] == pytest.approx(math.sqrt(2.0))


def test_gres_seg_exact_and_rule():
    rng = np.random.default_rng(3)
    n = 150
    ds = _days(n)
    oc = rng.standard_normal(n) * 0.02
    g3 = np.sqrt(3.0 / C.CASH_HOURS) * np.abs(oc) * np.sign(rng.standard_normal(n))
    r = ST.gres_seg(g3, oc, ds, n_boot=300)
    assert r["G"] == pytest.approx(3.0) and r["verdict"] == "supports"
    assert ST.gres_seg(np.sqrt(0.3 / C.CASH_HOURS) * oc, oc, ds, n_boot=300)["verdict"] == "contradicts"
    assert ST.gres_rule(1.6, 1.1, 2.0) == (True, False) and ST.gres_rule(1.4, 1.1, 2.0) == (False, False) and ST.gres_rule(0.7, 0.5, 0.95)[1]


def test_mon_seg_verdicts():
    rng = np.random.default_rng(4)
    n = 200
    ds = _days(n)
    wk = [f"w{i // 4}" for i in range(n)]
    f = rng.standard_normal(n) * 0.01
    ok = ST.mon_seg(f[:50], f[:50] + 0.0005 * rng.standard_normal(50), wk[:50], ds[:50], f, f + 0.0005 * rng.standard_normal(n), wk, ds, 0.5,
                    n_boot=200, min_mondays=10, n_cal=300)
    assert ok["verdict"] == "supports"
    bad = ST.mon_seg(f[:50], f[:50] + 0.01 * rng.standard_normal(50), wk[:50], ds[:50], f, f + 0.0005 * rng.standard_normal(n), wk, ds, 0.5,
                     n_boot=200, min_mondays=10, n_cal=300)
    assert bad["verdict"] == "contradicts"
    few = ST.mon_seg(f[:5], f[:5], wk[:5], ds[:5], f, f, wk, ds, 0.5, n_boot=50)
    assert few["verdict"] == "inconclusive"


def test_oo_beta_recovers_known_beta():
    rng = np.random.default_rng(5)
    days = _days(110, "2025-04-01")
    lf = np.cumsum(rng.standard_normal(len(days)) * 0.01)
    ts = [C.et_ms(d, 8) for d in days]
    fut = _fut_frame(ts, list(100 * np.exp(lf)))
    le = 2.0 * lf + np.cumsum(rng.standard_normal(len(days)) * 0.001)
    etf = pl.DataFrame({"ds": days, "open": 50 * np.exp(le)})
    beta = DA.oo_beta(etf, fut)
    assert len(beta) > 30 and abs(np.median(list(beta.values())) - 2.0) < 0.05
    first = min(beta)
    assert days.index(first) >= C.BETA_MIN     # needs 40 usable returns before the morning


def test_later_refuses_before_read_date():
    from ai_trader.research.discx import later as L

    with pytest.raises(SystemExit):
        L.read(now=datetime(2027, 7, 5, 23, 59, tzinfo=UTC))


def test_guard_refuses_outside_out(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
