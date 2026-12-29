"""Offline tests for FWDREG (block FWDREG): read guards refuse before their condition, write guard, determinism on fixtures.
No lake reads."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.fwdreg import common as C
from ai_trader.research.fwdreg import f3b, ofi5, s3r


# ------------------------------------------------------------------ guards
def test_write_guard_refuses_lake_and_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "research" / "x.json")
    assert C.guard(C.OUT / "t" / "x.json").parent.exists()


def test_count_gate_stopping_rule():
    with pytest.raises(SystemExit):
        C.count_gate("H-FWDREG-S3R", 79, 80, date(2027, 6, 1))
    assert C.count_gate("H-FWDREG-S3R", 80, 80, date(2027, 6, 1)) == 80
    assert C.count_gate("H-FWDREG-S3R", 95, 80, date(2027, 6, 1)) == 80        # the first 80 only
    assert C.count_gate("H-FWDREG-S3R", 31, 80, C.BACKSTOP) == 31              # backstop read on what exists
    with pytest.raises(SystemExit):
        C.count_gate("H-FWDREG-S3R", 29, 80, C.BACKSTOP)                       # closes unread


def _shock_fixture(n_hours: int) -> pl.DataFrame:
    t0 = datetime(2027, 1, 1, tzinfo=UTC)
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n_hours):
        for s in ("AAA", "BBB")[: 1 + i % 2]:
            rows.append({"symbol": s, "event_ts": t0 + timedelta(hours=7 * i), "cell": "R4" if i % 3 else "R8", "sz": float(rng.normal(-0.1, 1))})
    return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "event_ts": pl.Datetime("us", "UTC"), "cell": pl.Utf8, "sz": pl.Float64})


def test_s3r_read_refuses_before_count(monkeypatch):
    monkeypatch.setattr(s3r, "check_settings", lambda: None)
    monkeypatch.setattr(s3r, "events", lambda as_of, start: _shock_fixture(30))   # 20 low-cell hours < 80
    called = []
    monkeypatch.setattr(s3r, "reproduce", lambda: called.append(1))
    with pytest.raises(SystemExit):
        s3r.read(as_of=datetime(2027, 3, 1, tzinfo=UTC), today=date(2027, 3, 1))
    assert not called   # refused before any statistic or reproduction


def test_f3b_read_refuses_before_count(monkeypatch):
    monkeypatch.setattr(f3b, "valid_days", lambda as_of, upto: [C.F3B_FROM + timedelta(days=i) for i in range(10)])
    monkeypatch.setattr(f3b, "build_events", lambda *a, **k: pytest.fail("statistic computed before the gate"))
    with pytest.raises(SystemExit):
        f3b.read(as_of=datetime(2027, 2, 1, tzinfo=UTC), today=date(2027, 2, 1))


def test_ofi5_read_refuses_before_count(monkeypatch):
    days = [C.OFI_FROM + timedelta(days=i) for i in range(12)]
    fake = pl.DataFrame({"day": [d for d in days for _ in range(40)], "n": [1000] * 480, "ic": [0.0] * 480, "ic_s": [0.0] * 480,
                         "symbol": [f"S{j}" for _ in days for j in range(40)]})
    monkeypatch.setattr(ofi5, "last_complete_day", lambda as_of: days[-1])
    monkeypatch.setattr(ofi5, "panel", lambda *a, **k: fake)
    monkeypatch.setattr(ofi5, "reproduce", lambda: pytest.fail("reproduction before the gate"))
    with pytest.raises(SystemExit):
        ofi5.read(as_of=datetime(2027, 1, 15, tzinfo=UTC), today=date(2027, 1, 15))
    monkeypatch.setattr(ofi5, "last_complete_day", lambda as_of: None)
    with pytest.raises(SystemExit):
        ofi5.read(as_of=datetime(2026, 12, 30, tzinfo=UTC), today=date(2026, 12, 30))


def test_check_repro_refuses_on_mismatch():
    with pytest.raises(SystemExit):
        C.check_repro("H-FWDREG-S3R", {"a": 1.0}, {"a": 1.1}, 1e-6)
    assert C.check_repro("H-FWDREG-S3R", {"a": 1.0}, {"a": 1.0 + 1e-9}, 1e-6)["ok"]


# ------------------------------------------------------------------ frozen definitions
def test_universes_frozen_and_disjoint():
    assert len(ofi5.UNIVERSE) == 181 and len(set(ofi5.UNIVERSE)) == 181
    assert not set(ofi5.UNIVERSE) & set(ofi5.LEAD)
    assert ofi5.LEAD == f3b.PERPS
    assert len(s3r.UNIVERSE) == 23
    from ai_trader.research import vector_study as vs
    assert list(vs.UNIVERSE) == s3r.UNIVERSE


def test_copied_statistics_match_untested1():
    from ai_trader.research.untested1 import common as U
    rng = np.random.default_rng(3)
    x = rng.normal(0.1, 1, 300)
    assert C.nw_t(x, 3) == U.nw_t(x, 3)
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}
    assert C.holm(p) == U.holm(p)


# ------------------------------------------------------------------ determinism on fixtures
def _flow_fixture(symbols, start, minutes, seed):
    rng = np.random.default_rng(seed)
    ts = [start + timedelta(minutes=i) for i in range(minutes)]
    rows = []
    for k, s in enumerate(symbols):
        mid = 100 * np.exp(np.cumsum(rng.normal(0, 5e-4, minutes)))
        for i in range(minutes):
            if (i + 13 * k) % 97 == 0:
                continue   # gaps
            b, a = rng.gamma(2, 1e4), rng.gamma(2, 1e4)
            rows.append({"symbol": s, "event_ts": ts[i], "buy_notional": b, "sell_notional": a, "mid": float(mid[i]),
                         "ofi": float(rng.normal(0, 50)), "depth_bid_25": float(rng.gamma(5, 200)), "depth_ask_25": float(rng.gamma(5, 200))})
    return pl.DataFrame(rows).with_columns(pl.col("event_ts").dt.replace_time_zone("UTC"))


def test_s3r_cluster_deterministic():
    e = _shock_fixture(60)
    low = e.filter(pl.col("cell").is_in(list(s3r.LOW)))
    a, b = s3r.cluster(s3r.first_clusters(low, 25)), s3r.cluster(s3r.first_clusters(low, 25))
    assert a == b and a["n_clusters"] == 25
    g = s3r.first_clusters(low, 25).group_by("event_ts").agg(pl.col("sz").mean()).sort("event_ts")
    assert abs(a["mean"] - g["sz"].mean()) < 1e-12


def test_f3b_events_deterministic_and_decision():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    sp = C.grid(_flow_fixture(["BTCUSDT"], start, 3 * 1440, 11), ["BTCUSDT"], start, start + timedelta(days=3))
    li = C.grid(_flow_fixture(["BTCUSDT"], start, 3 * 1440, 12), ["BTCUSDT"], start, start + timedelta(days=3))
    e1, e2 = f3b.pair_events(sp, li, "BTCUSDT"), f3b.pair_events(sp, li, "BTCUSDT")
    assert e1 == e2 or (len(e1) == len(e2) and all(str(a) == str(b) for a, b in zip(e1, e2, strict=True)))
    assert all(e["event_ts"] >= start + timedelta(minutes=720) for e in e1)     # z needs 720 observed minutes
    res = {f"h{h}": {"mean": 0.1, "p_gt": p, "p_lt": 1 - p} for h, p in zip(f3b.HORIZONS, (0.004, 0.2, 0.3, 0.4), strict=True)}
    assert f3b.decide(res)["verdict"] == "supports"                               # Holm 0.016 < 0.05
    res["h5"]["p_gt"] = 0.02                                                      # Holm 0.08
    assert f3b.decide(res)["verdict"] == "inconclusive"
    neg = {f"h{h}": {"mean": -0.1, "p_gt": 0.999, "p_lt": 0.001} for h in f3b.HORIZONS}
    assert f3b.decide(neg)["verdict"] == "contradicts"


def test_ofi5_day_ic_deterministic_and_windowing_exact():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    full = C.grid(_flow_fixture(["AAA"], start, 4 * 1440, 21), ["AAA"], start, start + timedelta(days=4))
    t_full = ofi5.symbol_day_ic(ofi5.f1_features(full))
    assert t_full.equals(ofi5.symbol_day_ic(ofi5.f1_features(full)))
    # the read's per-window grid (one warm-up day before the scored day) gives the same day-3 IC as the full grid
    sub = full.filter(pl.col("event_ts") >= start + timedelta(days=1))
    t_sub = ofi5.symbol_day_ic(ofi5.f1_features(sub))
    d3 = date(2027, 1, 3)
    a, b = t_full.filter(pl.col("day") == d3).row(0, named=True), t_sub.filter(pl.col("day") == d3).row(0, named=True)
    assert a["n"] == b["n"] and abs(a["ic"] - b["ic"]) < 1e-9
    dd = ofi5.daily(t_full.with_columns(pl.lit("AAA").alias("symbol")))
    assert dd.height == 4 and (dd["k"] == 1).all()
