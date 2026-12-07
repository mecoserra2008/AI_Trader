"""BIAS stage 2: SRZ forward stream. srz.forward.resolve with flow_1m hold / break (point in time, pending until the 1m
window is covered, forward origins only), the H-SRZ-4 forward contrast, and the hourly runner (research.srz.runner)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.srz import forward as FW
from ai_trader.research.srz import runner as RN

O0 = datetime(2026, 12, 8, tzinfo=UTC)


class _Lake:
    """Lake stand-in: 1h bars flat at 100, the bar opening at O0 + 2 h trades up to 101.2; each bar known 2 s after close."""

    def __init__(self):
        self.calls = []

    def read_asof(self, table, as_of, symbols=None, start=None, end=None, filters=None, columns=None):
        self.calls.append((table, as_of))
        ts = [O0 + timedelta(hours=k) for k in range(30)]
        hi = [101.2 if k == 2 else 100.3 for k in range(30)]
        df = pl.DataFrame({"event_ts": ts, "open": 100.0, "high": hi, "low": 99.7, "close": 100.0, "volume": 1.0,
                           "known": [t + timedelta(hours=1, seconds=2) for t in ts]})
        df = df.filter((pl.col("event_ts") >= start) & (pl.col("event_ts") < end) & (pl.col("known") <= as_of))
        return df.drop("known")


def _frow(conf: int = 1) -> dict:
    return {"schema": FW.SCHEMA, "row_id": "X", "symbol": "BTCUSDT", "origin_ts": O0.isoformat(), "side": "above", "rank": 0,
            "context": {"sigma_1h": 0.005}, "zone": {"lo": 101.0, "hi": 101.5, "confluence": conf},
            "pred": {"p_touch_4h": 0.3, "p_touch_24h": 0.6, "p_touch_vol_ref_4h": 0.3, "p_touch_vol_ref_24h": 0.6, "p_hold": 0.5, "p_null": 0.55},
            "biases": ["H-SRZ-1", "H-SRZ-3", "H-SRZ-4"] + (["H-SRZ-2"] if conf >= 2 else []), "outcome": None}


def _minutes(n_cov: int, hold_at: int = 30):
    def f(sym, start, end, as_of):
        ms0 = int(start.timestamp() * 1000)
        cov = np.array([ms0 + 60_000 * k for k in range(n_cov)], dtype=np.int64)
        hi = np.full(n_cov, 100.5)
        lo = np.full(n_cov, 100.3)
        hi[10:] = 101.1                       # first 1m touch of the near edge (101) at minute 10
        lo[10:] = 100.8                       # stays inside 1 sigma of the near edge after the touch
        lo[hold_at:] = 100.0                  # then backs off > 1 sigma below it: hold
        return cov, cov, hi, lo, "flow_1m"
    return f


def test_resolve_hold_from_flow_1m_and_pending_until_covered():
    as_of = O0 + timedelta(hours=30)
    o = FW.resolve(_frow(), as_of, lake=_Lake(), minutes=_minutes(25 * 60))["outcome"]
    assert o["touch_hour"] == 3 and o["touch_4h"] and o["touch_24h"] and o["hold_break"] == "hold" and o["hold_src"] == "flow_1m"
    assert o["scores"]["hold_minus_null"] == pytest.approx(1 - 0.55)
    # 1m rows only up to minute 20: the hold at minute 30 is not decidable yet -> pending (the runner retries)
    o2 = FW.resolve(_frow(), as_of, lake=_Lake(), minutes=_minutes(20))["outcome"]
    assert "hold_break" not in o2 and "hold_pending" in o2 and "hold_minus_null" not in o2["scores"]
    assert not RN.is_final({**_frow(), "outcome": o2}, as_of) and RN.is_final({**_frow(), "outcome": o}, as_of)
    # origins before FORWARD_FROM never read 1m data
    called = []
    FW.resolve(_frow() | {"origin_ts": "2026-12-01T00:00:00+00:00"}, datetime(2026, 12, 2, 6, tzinfo=UTC), lake=_Lake(),
               minutes=lambda *a: called.append(a))
    assert not called


def test_resolve_reads_bars_as_of_its_own_time():
    lk = _Lake()
    FW.resolve(_frow(), O0 + timedelta(hours=5, minutes=1), lake=lk, minutes=_minutes(0))
    assert lk.calls and all(t == O0 + timedelta(hours=5, minutes=1) for _, t in lk.calls)
    o = FW.resolve(_frow(), O0 + timedelta(hours=5, minutes=1), lake=_Lake(), minutes=_minutes(0))["outcome"]
    assert o["touch_hour"] == 3 and o["touch_4h"] is True


def test_summarize_h_srz_4_confluence_contrast():
    rows = []
    for d in range(3):
        o = (O0 + timedelta(days=d)).isoformat()
        for conf, v in ((1, 0.2), (2, -0.1), (3, -0.3)):
            rows.append({"origin_ts": o, "biases": ["H-SRZ-3", "H-SRZ-4"], "zone": {"confluence": conf},
                         "outcome": {"scores": {"hold_minus_null": v + 0.01 * d}}})
    t = {x["hypothesis"]: x for x in FW.summarize(rows, O0 + timedelta(days=5))}
    assert t["H-SRZ-4"]["n"] == 3 and t["H-SRZ-4"]["est"] == pytest.approx(-0.2 - 0.2)
    from ai_trader.research.biases import criterion_sign

    assert criterion_sign(t["H-SRZ-4"]["criterion"]) == 1.0 and criterion_sign(t["H-SRZ-3"]["criterion"]) == -1.0


def test_runner_emits_once_per_origin_resolves_and_keeps_point_in_time_status(tmp_path):
    calls = {"emit": 0}

    def emit(sym, as_of):
        calls["emit"] += 1
        o = as_of.replace(minute=0, second=0, microsecond=0)
        return [_frow() | {"symbol": sym, "origin_ts": o.isoformat(), "row_id": f"{sym}|{o.isoformat()}|above|0"}]

    def resolve(row, as_of):
        return {**row, "outcome": {"touch_4h": False, "touch_24h": False, "touch_hour": None,
                                   "scores": {"dll_4h": 0.01, "dll_24h": 0.02, "y24_minus_ref": -0.6}}}

    quiet = {"emit_fn": emit, "resolve_fn": resolve, "log": lambda *_: None, "out": tmp_path}
    t1 = O0 + timedelta(minutes=5)
    RN.run(t1, symbols=["BTCUSDT", "SPYUSDT"], **quiet)
    RN.run(t1 + timedelta(minutes=20), symbols=["BTCUSDT"], **quiet)
    assert calls["emit"] == 1                                     # SPYUSDT never; one emission per origin
    res = RN.run(t1 + timedelta(hours=25), symbols=["BTCUSDT"], **quiet)
    assert res["resolved"] >= 1 and res["scored_rows"] >= 1
    rows = RN._read_jsonl(tmp_path / "rows" / "2026-12-08.jsonl")
    assert all(RN.is_final(r, t1 + timedelta(hours=25)) for r in rows if r["origin_ts"] == O0.isoformat())
    hist = RN._read_jsonl(tmp_path / "status_history.jsonl")
    assert len(hist) == 3 and RN.status_at(tmp_path / "status_history.jsonl", t1 + timedelta(minutes=1))["as_of"] == t1.isoformat()
    assert RN.run(datetime(2026, 12, 6, tzinfo=UTC), symbols=["BTCUSDT"], **quiet)["skipped"]
