"""LIQMAP (offline): helpers, the event rule, the netted replay, metric sanity and the later-read swap. No lake access."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.liqmap import cal, decay, oidrop
from ai_trader.research.liqmap import common as C


def test_log_ratio_unit():
    assert C.lr(0.0, 0.0) == 0.0
    assert abs(C.lr(1000.0, 0.0) - math.log(2)) < 1e-12
    assert abs(C.lr(0.0, 3000.0) + math.log(4)) < 1e-12


def test_sign_test_and_boot_median():
    day = np.repeat(np.arange(20), 5)
    y = np.full(100, -3.0)
    r = C.sign_test_de(y, day, C.CAL_THR)
    assert r["share_below"] == 1.0 and r["p"] < 1e-6
    dr = C.boot_median(y, day, B=50)
    assert dr.shape == (50,) and np.all(dr == -3.0)
    assert C.boot_median(np.array([]), np.array([]), B=5).size == 0
    assert C.p_ge(np.array([0.0, 1.0, 2.0]), 1.5) == 0.5


def test_cal_stats_rules():
    day = np.repeat(np.arange(12), 4)
    over = cal.cal_stats(np.full(48, -4.0), day, np.zeros(48), np.full(48, 5e4))
    assert over["pass"] and not over["fail"] and over["ratio_of_sums"] == 0.0
    fair = cal.cal_stats(np.zeros(48), day, np.full(48, 5e4), np.full(48, 5e4))
    assert fair["fail"] and not fair["pass"]
    assert cal.cal_stats(np.zeros(5), np.arange(5), np.zeros(5), np.ones(5))["median"] is None


def _mins(t0: int, closes: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"minute": np.arange(t0, t0 + len(closes), dtype=np.int64), "high": closes, "low": closes, "close": closes,
                         "notional": [1.0] * len(closes)})


def test_symbol_events_touch_and_dedupe():
    snap = C.ms(2026, 12, 20, 10, 9)
    a = snap // C.MIN
    path = [100.0] * 5 + [98.9] * 3 + [100.0] * 80          # enters the 99.0 bin at minute a + 5
    fm = _mins(a, path)
    centre = 99.0
    mp = pl.DataFrame({"snap": [snap, snap + 30 * C.MIN], "price": [100.0, 100.0], "side": ["long", "long"], "rank": [0, 0],
                       "center": [centre, centre * math.exp(0.3 * C.STEP)], "est": [1e5, 2e5], "dist_pct": [-1.0, -0.9]})
    cov = np.arange(a, a + 200, dtype=np.int64)
    ev = cal.symbol_events("X", mp, fm, cov)
    assert len(ev) == 1                                   # same absolute bin and day: one event, the earliest touch
    e = ev[0]
    assert e["touch"] == a + 5 and e["snap"] == snap and e["covered"] and e["lag_min"] == 5
    ev2 = cal.symbol_events("X", mp, fm, np.arange(a, a + 10, dtype=np.int64))
    assert not ev2[0]["covered"]                          # a realised minute uncovered -> not eligible
    short = mp.with_columns(pl.lit("short").alias("side"), pl.lit(101.0).alias("center"))
    assert cal.symbol_events("X", short, fm, cov) == []   # never reached


def _frames(n: int, oi: list[float]) -> tuple[pl.DataFrame, pl.DataFrame]:
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    et = [t0 + timedelta(hours=i) for i in range(n)]
    b = pl.DataFrame({"event_ts": et, "open": [100.0] * n, "high": [100.2] * n, "low": [99.8] * n, "close": [100.0] * n})
    b = b.with_columns((pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"))
    o = pl.DataFrame({"event_ts": et + [t0 + timedelta(hours=n)], "oi": oi}).with_columns(pl.col("event_ts").alias("known_ts"))
    return b, o


def test_replay_gross_equals_live_and_net_le_gross():
    from ai_trader.desk.geometry import liq_map

    n = 60
    rng = np.random.default_rng(0)
    oi = list(1000 + np.cumsum(rng.normal(0, 5, n + 1)))
    b, o = _frames(n, oi)
    as_of = datetime(2026, 12, 1, tzinfo=UTC) + timedelta(hours=n)
    g = cal.replay(b, o, as_of, 100.0, net=False)
    nt = cal.replay(b, o, as_of, 100.0, net=True)
    lm = liq_map(b, o, as_of, 100.0)
    top = max(g[0], key=g[0].get)
    assert round(g[0][top]) == lm["long_liq_below"][0]["est_usd"]
    assert abs(100.0 * math.exp((top + 0.5) * C.STEP) - lm["long_liq_below"][0]["price"]) < 1e-6
    for side in (0, 1):
        for k, v in g[side].items():
            assert nt[side].get(k, 0.0) <= v + 1e-9
    mono = list(1000.0 + np.arange(n + 1))                 # OI never falls: netting changes nothing
    b2, o2 = _frames(n, mono)
    assert cal.replay(b2, o2, as_of, 100.0, net=True) == cal.replay(b2, o2, as_of, 100.0, net=False)


def test_rel_k_and_dist_bucket():
    assert all(cal.rel_k(50 * math.exp((k + 0.5) * C.STEP), 50.0) == k for k in range(-30, 30))
    assert cal.dist_bucket(-1.0) == "<2%" and cal.dist_bucket(3.0) == "2-5%" and cal.dist_bucket(-7.0) == ">5%"


def test_net_stats_materiality():
    d = np.repeat(np.arange(12), 3)
    small = cal.net_stats(np.full(36, 1e5), np.full(36, 0.97e5), np.zeros(36), d)
    assert small["mean_gain"] > 0 and not small["pass"] and small["fail"]
    big = cal.net_stats(np.full(36, 1e5), np.full(36, 1e3), np.zeros(36), d)
    assert big["pass"]


def test_decay_stats_pooled_joint_days():
    bk = np.array(["young"] * 40 + ["old"] * 40)
    days = np.r_[np.arange(40) // 4, np.arange(40) // 4]   # the same days carry both buckets (two maps)
    rng = np.random.default_rng(2)
    r = decay.decay_stats(np.r_[1 + 0.1 * rng.normal(size=40), 0.05 * rng.normal(size=40)], bk, days)
    assert r["pass"] and r["T"] < 0 and r["days"] == 10
    r = decay.decay_stats(np.r_[np.ones(40), np.ones(40)], bk, days)
    assert r["fail"] and not r["pass"]
    assert decay.bucket(1.0) == "young" and decay.bucket(5.0) == "mid" and decay.bucket(12.0) == "old" and decay.bucket(25.0) == "mid"


def test_oidrop_stats_rules():
    d = np.arange(30)
    assert oidrop.oidrop_stats(np.full(30, 0.01), d, np.full(30, 0.01), np.ones(30))["pass"]
    assert oidrop.oidrop_stats(np.full(30, 0.4), d, np.full(30, 0.4), np.ones(30))["fail"]
    assert oidrop.oidrop_stats(np.full(5, 0.01), np.arange(5), np.full(5, 0.01), np.ones(5))["median"] is None


def test_guard_refuses_outside():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "research" / "hypotheses.yaml")
    assert C.guard(C.OUT / "x" / "y.json").name == "y.json"


def test_later_configure_swaps_window(monkeypatch):
    from ai_trader.research.liqgate import common as LC
    from ai_trader.research.liqmap import later

    for mod, names in ((C, ("OUT", "CAP", "AS_OF", "LIQ_START", "MONTH_PARTS", "SNAP_PARTS")), (LC, ("AS_OF", "LIQ_START"))):
        for n in names:
            monkeypatch.setattr(mod, n, getattr(mod, n))
    later.configure("H-AUD-LQMAP-CAL-L")
    assert C.AS_OF == C.ms(2027, 3, 1) and C.LIQ_START == C.ms(2027, 1, 1) and LC.AS_OF == C.AS_OF
    assert C.SNAP_PARTS["A"] == (C.ms(2027, 1, 1), C.ms(2027, 2, 1)) and C.OUT.name == "H-AUD-LQMAP-CAL-L"
