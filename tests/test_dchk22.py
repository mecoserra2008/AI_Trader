"""DCHK22 offline tests (no data files, no git, no network)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np

from ai_trader.research.dchk22 import ethopt, holgate, later, notional, nullcal


def test_month_arithmetic_and_schedule():
    assert ethopt.month_add("2026-12", 1) == "2027-01" and ethopt.month_add("2027-01", -1) == "2026-12"
    assert ethopt.month_end("2024-02") == date(2024, 2, 29)
    w = timedelta(days=763.5)
    d = {"months": {"2024-11": {"file": "eth_2024-11.parquet", "manifest": {"complete": True},
                                "footer": {"min_hour": datetime(2024, 11, 21, tzinfo=UTC), "max_hour": datetime(2024, 11, 30, 23, tzinfo=UTC), "rows": 1}}}}
    sch = ethopt.schedule(d, {"window": w}, date(2027, 1, 2), last="2024-12")
    row = {x["month"]: x for x in sch}
    assert row["2024-11"]["status"] == "complete" and row["2024-12"]["status"] == "absent"
    assert row["2024-12"]["drop_starts"] == (datetime(2024, 12, 1, tzinfo=UTC) + w).date()


def test_nullcal_family_and_rates():
    assert nullcal.family("the bare HAC t > 1.645 rule falsely passed 25.5 %") == "HAC"
    assert nullcal.family("the nested model's DM t rule") == "DM"
    assert nullcal.family("the ideation's block label-swap rule passes falsely 20.2 %") == "label-swap / randomisation"
    assert nullcal.family("entry-day bootstrap") == "bootstrap"
    assert nullcal.rates("false pass 8.5 % and 10.8 %; size 0.065") == [8.5, 10.8, 6.5]
    assert nullcal.units("One sentence. Two; three. Four\n| a | b |") == ["One sentence.", "Two; three.", "Four", "| a | b |"]


def test_later_quarter_and_classes():
    assert later.quarter("2027-02-03") == "2027Q1" and later.quarter(None) == "undated" and later.quarter("2029-01-15") == "later"
    x = {"read_rule": "read on or after 2027-09-14", "note": "blocked on a by1h refresh", "program": "BYBOOK", "feed": "loop"}
    cls = later.classify(x, {}, "")
    assert "by1h / by4h refresh" in cls and "desk loop process" in cls
    assert later.classify({"feed": "passive"}, {}, "") == ["none found"]


def test_holgate_share():
    s = holgate.share([True, False, None, True])
    assert s == {"admitted": 2, "judged": 3, "share": 2 / 3}
    assert holgate.share([None])["share"] is None


def test_entry_qv_exact_fallback_none():
    h = notional.H1
    ts = np.arange(0, 48 * h, h, dtype=np.int64)
    qv = np.arange(48, dtype=float) + 1
    q, how, m24 = notional.entry_qv(ts, qv, 30 * h)
    assert how == "exact" and q == 31.0 and m24 == float(np.median(qv[6:30]))
    ts2 = np.delete(ts, 30)
    qv2 = np.delete(qv, 30)
    q, how, _ = notional.entry_qv(ts2, qv2, 30 * h)
    assert how == "fallback" and q == 30.0
    q, how, _ = notional.entry_qv(ts, qv, 100 * h)
    assert how == "fallback" or how == "none"
