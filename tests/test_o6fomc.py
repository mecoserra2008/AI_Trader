"""Offline tests for the O6FOMC block (synthetic data only; no data/ files needed)."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.o6fomc import analyse as A
from ai_trader.research.o6fomc import build as BD
from ai_trader.research.o6fomc import events as EV
from ai_trader.research.o6fomc import payer as PY
from ai_trader.research.o6fomc import perp as PP


def test_schedule_and_fomcbase_subset(tmp_path):
    ts = [datetime(2026, 1, 28, 19, tzinfo=UTC), datetime(2026, 3, 18, 18, tzinfo=UTC), datetime(2020, 3, 15, 21, tzinfo=UTC)]
    df = pl.DataFrame({"kind": ["fomc", "fomc", "fomc_unscheduled"], "name": ["a", "b", "c"], "scheduled_ts": ts,
                       "schedule_known_ts": ts, "source": ["x"] * 3})
    p = tmp_path / "ev.parquet"
    df.write_parquet(p)
    sched, every = EV.schedule(p)
    assert [d for d, _ in sched] == [date(2026, 1, 28), date(2026, 3, 18)]
    assert date(2020, 3, 15) in every and len(every) == 3
    assert sched[0][1] == int(ts[0].timestamp() * 1000)
    chk = EV.check_fomcbase(sched)
    assert chk["all_in_schedule"] is False                 # fomcbase holds six 2026 dates; this toy schedule has two
    assert set(chk["fomcbase"]) >= {"2026-01-28", "2026-03-18"}


def test_matched_days_weekday_and_exclusion():
    D = date(2025, 3, 19)                                  # Wednesday
    every = [D, date(2025, 2, 20)]                         # 02-20 is 1 day after week -4 (02-19) -> 02-19 excluded
    m = EV.matched_days(D, every)
    assert all(x.weekday() == D.weekday() for x in m)
    assert D not in m and len(m) == 7 and date(2025, 2, 19) not in m
    every2 = [D, D + timedelta(days=15)]                   # a statement 1 day after week +2 -> week +2 excluded
    m2 = EV.matched_days(D, every2)
    assert D + timedelta(days=14) not in m2 and D + timedelta(days=7) in m2
    assert EV.matched_days(D, [D], EV.PIT_WEEKS)[-1] == D - timedelta(days=7)


def test_rv_and_seg():
    p = np.exp(np.cumsum(np.r_[0.0, [0.01, -0.02, 0.03]]))
    assert math.isclose(BD.rv(p), 0.01 ** 2 + 0.02 ** 2 + 0.03 ** 2, rel_tol=1e-9)
    assert EV.seg(date(2026, 6, 30)) == "IS" and EV.seg(date(2026, 7, 1)) == "HO"


def _days_frame(rows):
    return pl.DataFrame(rows, infer_schema_length=None)


def test_event_premium_formula():
    D = date(2025, 3, 19)
    every = [D]
    m = EV.matched_days(D, every)
    rows = [{"day": D, "ok": True, "is_event": True, "w1": 3e-3, "rv1": 2e-3, "sig1": 1.0, "rv2": float("nan"), "tau1": 1 / 365, "e2": None,
             "w2": None, "tau2": None}]
    for x in m:
        rows.append({"day": x, "ok": True, "is_event": False, "w1": 2e-3, "rv1": 1.5e-3, "sig1": 0.8, "rv2": float("nan"), "tau1": 1 / 365,
                     "e2": None, "w2": None, "tau2": None})
    days = {"BTC": _days_frame(rows), "ETH": _days_frame(rows[:0] + [dict(rows[1], day=date(2020, 1, 1), is_event=False)])}
    pr = A.pricing(days, every)
    r = pr["BTC"][D]
    # pi = [(3 - 2) - (2 - 1.5)] / 2 = 0.25 ; iev = 3/2 - 1 = 0.5 ; rev = (2 - 1.5) / 2 = 0.25
    assert math.isclose(r["pi"], 0.25, rel_tol=1e-9) and math.isclose(r["iev"], 0.5) and math.isclose(r["rev"], 0.25)
    assert math.isclose(r["pi"], r["iev"] - r["rev"], rel_tol=1e-9)
    assert math.isclose(r["log"], math.log(3 / 2) - math.log(2 / 1.5), rel_tol=1e-9)
    assert pr["ETH"] == {}


def test_vega_and_window_stats():
    F, K, s, tau = np.array([100.0]), np.array([100.0]), np.array([0.5]), np.array([1 / 365])
    v = PY.vega_bs(F, K, s, tau)[0]
    from ai_trader.research import optx_core as C

    fd = (C.b76(100.0, 100.0, 0.51, 1 / 365, "C") - C.b76(100.0, 100.0, 0.49, 1 / 365, "C")) / 0.02
    assert math.isclose(v, fd, rel_tol=1e-3)
    t0 = 1_000_000_000_000
    exp = t0 + 2 * EV.DAY_MS
    t = pl.DataFrame({"ts": [t0 + 1, t0 + 2, t0 + 3, t0 + 4], "exp_ms": [exp] * 4, "K": [100.0] * 4, "cp": [1, -1, -1, 1],
                      "price": [0.01] * 4, "iv": [50.0] * 4, "index": [100.0] * 4, "side": [1, 1, 1, -1], "amount": [1.0, 1.0, 1.0, 1.0]})
    w = PY.window_stats(t, t0, t0 + 10, exp)
    assert math.isclose(w["I"], 0.5, rel_tol=1e-6) and math.isclose(w["I_put"], 0.5, rel_tol=1e-6)
    assert abs(w["I_call"]) < 1e-6
    assert PY.window_stats(t, t0 + 100, t0 + 200, exp)["n"] == 0


def test_verdict_rules():
    st = {"IS": {"mean": 0.3, "p": 0.01, "p_neg": 0.99, "tloc_loc": 0.2}, "HO": {"mean": 0.1, "p": 0.3}}
    assert A.pricing_verdict(st)["verdict"] == "supports"
    st2 = {"IS": {"mean": 0.3, "p": 0.01, "p_neg": 0.99, "tloc_loc": -0.1}, "HO": {"mean": 0.1, "p": 0.3}}
    assert A.pricing_verdict(st2)["verdict"] == "inconclusive"          # Student-t location must agree
    st3 = {"IS": {"mean": -0.3, "p": 0.99, "p_neg": 0.01, "tloc_loc": -0.2}, "HO": {"mean": -0.1, "p": 0.7}}
    assert A.pricing_verdict(st3)["verdict"] == "contradicts"
    mon = {"IS": {"mean": 0.3, "p": 0.1, "p_neg": 0.9}, "HO": {"mean": 0.1, "p": 0.3}}
    model_bad = {"IS": {"mean": -0.1}, "HO": {"mean": 0.0}}
    assert A.monet_verdict(mon, {"IS": {"mean": 0.2}, "HO": {}})["tier_3a"] is True
    assert A.monet_verdict(mon, model_bad)["tier_3a"] is False          # ALL-MODEL must keep the IS sign


def test_seg_stats_and_pool():
    s = {date(2025, 1, 1) + timedelta(days=7 * i): float(i % 3 - 1) + 0.5 for i in range(20)}
    s[date(2026, 8, 1)] = 1.0
    st = A.seg_stats(s)
    assert st["IS"]["n"] == 20 and st["HO"]["n"] == 1
    assert math.isclose(st["IS"]["mean"], np.mean([v for d, v in s.items() if d < EV.CUT]))
    p = A.pool({"BTC": {date(2025, 1, 1): 1.0, date(2025, 2, 1): 2.0}, "ETH": {date(2025, 1, 1): 3.0, date(2025, 2, 1): float("nan")}})
    assert p == {date(2025, 1, 1): 2.0, date(2025, 2, 1): 2.0}


def test_perp_record_synthetic():
    class FakePerp(PP.Perp):
        def __init__(self, ms, op):
            self.ms, self.op = ms, op

    t_start = EV.ms_of(date(2025, 1, 1))
    n = 24 * 60
    ms = t_start + np.arange(n, dtype=np.int64) * EV.H_MS
    rng = np.random.default_rng(1)
    op = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    P = FakePerp(ms, op)
    m = date(2025, 2, 12)
    off = 19 * EV.H_MS
    r = PP.rec(P, m, off)
    ts = EV.ms_of(m) + off
    sig = P.sigma_1h(ts - 24 * EV.H_MS)
    want = math.log(P.at(ts) / P.at(ts - 24 * EV.H_MS)) / (sig * math.sqrt(24))
    assert math.isclose(r["z_pre"], want, rel_tol=1e-12)
    assert np.isfinite(r["rv"]) and r["rv"] > 0
