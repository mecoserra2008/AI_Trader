"""Offline tests for the read-only IBKR historical-data adapter (no TWS needed)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from types import SimpleNamespace

import pandas as pd
import pytest

from ai_trader.data.ibkr import cache as cache_mod
from ai_trader.data.ibkr.cache import Cache, available_at, bars_to_frame, read
from ai_trader.data.ibkr.client import (
    ReadOnlyIB,
    ReadOnlyViolation,
    install_guard,
    redact,
)
from ai_trader.data.ibkr.contracts import UNIVERSE, RefusedSymbol, Spec, fx, get, stk
from ai_trader.data.ibkr.history import (
    CHUNKS,
    Fetcher,
    classify,
    covering_duration,
    grid_ends,
    ib_end,
)
from ai_trader.data.ibkr.pacer import Pacer, weight
from ai_trader.data.ibkr.probe import ORDER, summary_md
from ai_trader.data.ibkr.pull import jobs

# ---- contracts -------------------------------------------------------------------------------------------------


def test_contract_builders():
    e = fx("EUR.USD")
    assert (e.sec_type, e.symbol, e.currency, e.exchange) == ("CASH", "EUR", "USD", "IDEALPRO")
    assert e.whats == ("MIDPOINT", "BID_ASK") and not e.use_rth
    g = UNIVERSE["GLD"]
    assert (g.sec_type, g.primary_exchange, g.exchange) == ("STK", "ARCA", "SMART") and g.use_rth
    assert "ADJUSTED_LAST" in g.whats and g.primary_what == "TRADES"
    assert UNIVERSE["CL_CONT"].end_must_be_now and UNIVERSE["CL_CONT"].exchange == "NYMEX"
    assert UNIVERSE["XAUUSD"].sec_type == "CMDTY" and "TRADES" not in UNIVERSE["XAUUSD"].whats
    assert UNIVERSE["BTC_PAXOS"].primary_what == "AGGTRADES"
    assert UNIVERSE["2330_TWSE"].currency == "TWD"
    with pytest.raises(ValueError):
        fx("EURUSDX")
    with pytest.raises(KeyError):
        get("NOPE")


def test_spy_family_refused():
    for bad in ("SPY", "spy", "SPYUSDT"):
        with pytest.raises(RefusedSymbol):
            get(bad)
    with pytest.raises(RefusedSymbol):
        stk("SPY", "ARCA")
    assert not any(s.symbol.upper() in ("SPY", "SPYUSDT") for s in UNIVERSE.values())


def test_to_ib_contract():
    pytest.importorskip("ib_async")
    c = UNIVERSE["BRK_B"].to_ib()
    assert (c.secType, c.symbol, c.primaryExchange, c.currency) == ("STK", "BRK B", "NYSE", "USD")
    assert UNIVERSE["EURUSD"].to_ib().secType == "CASH"


def test_probe_order_covers_universe():
    assert sorted(ORDER) == sorted(UNIVERSE) and len(ORDER) == len(set(ORDER))


# ---- read-only guard -------------------------------------------------------------------------------------------


class _FakeClient:
    def placeOrder(self, *a):
        return "SENT"

    def reqPositions(self):
        return "SENT"

    def reqHistoricalData(self, *a):
        return "ok"

    def serverVersion(self):
        return 178


class _FakeIB:
    def __init__(self):
        self.client = _FakeClient()
        self.errorEvent = []

    def placeOrder(self, *a):
        return "SENT"

    def cancelOrder(self, *a):
        return "SENT"

    def reqAccountSummary(self):
        return "SENT"

    def accountValues(self):
        return "SENT"

    def reqHistoricalData(self, *a, **k):
        return ["bar"]

    def qualifyContracts(self, *a):
        return list(a)

    def isConnected(self):
        return True


def test_readonly_facade_blocks_everything_off_allowlist():
    ib = _FakeIB()
    ro = ReadOnlyIB(ib, port=7497)
    assert ro.reqHistoricalData() == ["bar"] and ro.isConnected()
    for name in ("placeOrder", "cancelOrder", "reqAccountSummary", "accountValues", "positions", "managedAccounts",
                 "reqPositions", "whatIfOrder", "client", "reqGlobalCancel", "anything_else"):
        with pytest.raises(ReadOnlyViolation):
            getattr(ro, name)
    with pytest.raises(ReadOnlyViolation):
        ro.port = 1
    # the underlying objects are disarmed too, so a stray reference cannot send an order
    for fn in (ib.placeOrder, ib.cancelOrder, ib.reqAccountSummary, ib.accountValues, ib.client.placeOrder,
               ib.client.reqPositions):
        with pytest.raises(ReadOnlyViolation):
            fn()
    assert ib.client.reqHistoricalData() == "ok" and ro.server_version == 178


def test_guard_on_real_ib_async_object():
    ib_async = pytest.importorskip("ib_async")
    ib = ib_async.IB()                       # never connected
    blocked = install_guard(ib)
    must = {"IB.placeOrder", "IB.cancelOrder", "IB.reqGlobalCancel", "IB.whatIfOrder", "IB.reqPositions",
            "IB.reqAccountSummary", "IB.reqAccountUpdates", "IB.accountValues", "IB.managedAccounts", "IB.portfolio",
            "IB.reqExecutions", "IB.reqPnL", "IB.exerciseOptions", "Client.placeOrder", "Client.cancelOrder",
            "Client.reqAccountUpdates", "Client.reqPositions", "Client.reqPnL"}
    assert must <= set(blocked)
    with pytest.raises(ReadOnlyViolation):
        ib.placeOrder(None, None)
    with pytest.raises(ReadOnlyViolation):
        ib.client.placeOrder(1, None, None)
    with pytest.raises(ReadOnlyViolation):
        ib.reqAccountSummary()
    # market-data calls are untouched
    for n in ("reqHistoricalData", "reqHeadTimeStamp", "qualifyContracts", "reqContractDetails"):
        assert not any(b.endswith("." + n) for b in blocked)


def test_redaction():
    s = redact("account DU0000001 and U0000002 from 10.0.0.9 via 127.0.0.1")
    assert "DU0000001" not in s and "U0000002" not in s and "10.0.0.9" not in s and "127.0.0.1" in s


# ---- pacer -----------------------------------------------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, d):
        self.t += d


def test_pacer_window_and_bid_ask_weight():
    clk = _Clock()
    p = Pacer(max_weight=10, window=600, clock=clk, sleep=clk.sleep, per_contract_max=100)
    assert weight("BID_ASK") == 2 and weight("TRADES") == 1
    for i in range(10):
        assert p.acquire(("k", i), ("c", i), 1) == 0
    assert p.used == 10
    waited = p.acquire(("k", 99), ("c", 99), 2)          # needs the two oldest to expire
    assert 599 < waited < 602 and clk.t >= 600


def test_pacer_identical_and_per_contract():
    clk = _Clock()
    p = Pacer(max_weight=100, clock=clk, sleep=clk.sleep, ident_gap=15.5, per_contract_max=5, per_contract_window=2)
    p.acquire("same", "c1")
    assert p.delay("same", "c1") == pytest.approx(15.5)
    for i in range(4):
        p.acquire(("x", i), "c1")
    assert p.delay(("y", 0), "c1") == pytest.approx(2.0)   # 5 already in 2 s for c1
    assert p.delay(("y", 0), "c2") == 0
    p.penalize(60)
    assert p.delay(("z", 0), "c3") == pytest.approx(60)
    with pytest.raises(ValueError):
        p.acquire("big", "c", 101)


# ---- cache + PIT reader ----------------------------------------------------------------------------------------


def _bar(ts, o, h, lo, c, v=100):
    return SimpleNamespace(date=ts, open=o, high=h, low=lo, close=c, volume=v, average=(h + lo) / 2, barCount=3)


def test_available_at():
    s = available_at(pd.Series(pd.to_datetime(["2026-12-08T14:30:00Z"])), "5 mins")
    assert s.iloc[0] == pd.Timestamp("2026-12-08T14:35:00Z")
    d = available_at(pd.Series(pd.to_datetime(["2026-12-08"], utc=True)), "1 day")
    assert d.iloc[0] == pd.Timestamp("2026-12-09T00:00:00Z")


def test_cache_roundtrip_and_pit_read(tmp_path):
    c = Cache(tmp_path)
    c.register("IBIT", 123, {"symbol": "IBIT"})
    t0 = datetime(2026, 12, 8, 14, 30, tzinfo=UTC)
    bars = [_bar(t0 + timedelta(minutes=5 * i), 50, 50.2, 49.9, 50.1) for i in range(4)]
    fetched = t0 + timedelta(minutes=17)                   # 4th bar (14:45-14:50) still forming
    df = bars_to_frame(bars, "5 mins", fetched)
    p = c.chunk_path(123, "BID_ASK", "5 mins", t0 + timedelta(minutes=20), "8 D")
    c.put(p, df, {"n": 4})
    assert Cache.meta(p)["n"] == 4 and "BID_ASK" in str(p) and p.name.startswith("20261208T145000Z_8D")
    # a later re-fetch of the same window revises the last bar; the reader keeps the newest fetch
    df2 = bars_to_frame([_bar(t0 + timedelta(minutes=15), 51, 51.5, 50.5, 51.2)], "5 mins", t0 + timedelta(hours=1))
    c.put(c.chunk_path(123, "BID_ASK", "5 mins", None, "1 D", t0 + timedelta(hours=1)), df2)
    out = read("IBIT", "BID_ASK", "5 mins", as_of=t0 + timedelta(minutes=10), root=tmp_path)
    assert list(out.index) == [pd.Timestamp(t0), pd.Timestamp(t0 + timedelta(minutes=5))]   # PIT cut
    assert {"bid_avg", "ask_avg", "mid_avg", "spread_avg"} <= set(out.columns)
    assert out.index.tz is not None and str(out.index.tz) == "UTC" and out.attrs["pit"]
    full = read("IBIT", "BID_ASK", "5 mins", as_of="2026-12-09", root=tmp_path)
    assert len(full) == 4 and full["bid_avg"].iloc[-1] == 51        # newest fetch of 14:45 wins
    assert (full.index.diff()[1:] == pd.Timedelta(minutes=5)).all()
    assert read(123, "BID_ASK", "5 mins", as_of="2026-12-09", root=tmp_path).equals(full)


def test_daily_bars_and_adjusted_flag(tmp_path):
    c = Cache(tmp_path)
    df = bars_to_frame([_bar(date(2026, 12, 7), 1, 2, 0.5, 1.5), _bar(date(2026, 12, 8), 1, 2, 0.5, 1.6)], "1 day",
                       datetime(2026, 12, 9, 1, tzinfo=UTC))
    c.put(c.chunk_path("CONTFUT_CL_NYMEX", "ADJUSTED_LAST", "1 day", None, "2 Y"), df)
    c.register("CL_CONT", 999, {}, sid="CONTFUT_CL_NYMEX")
    out = read("CL_CONT", "ADJUSTED_LAST", "1 day", as_of="2026-12-08T23:00:00Z", root=tmp_path)
    assert len(out) == 1 and not out.attrs["pit"] and out.attrs["sid"] == "CONTFUT_CL_NYMEX"
    assert read("CL_CONT", "ADJUSTED_LAST", "1 day", as_of="2026-12-09", root=tmp_path).shape[0] == 2


def test_read_unknown_key(tmp_path):
    with pytest.raises(KeyError):
        read("GLD", "TRADES", "1 day", as_of="2026-12-09", root=tmp_path)


# ---- history: classification, chunk grid, fetcher with a fake connection ---------------------------------------


def test_classify():
    assert classify([], 5)[0] == "OK"
    assert classify([(10167, "Displaying delayed market data")], 5)[0] == "OK_DELAYED"
    assert classify([(2104, "Market data farm connection is OK")], 0)[0] == "TIMEOUT"
    assert classify([(162, "Historical Market Data Service error message:No market data permissions for ARCA STK")],
                    0)[0] == "NO_PERMISSION"
    assert classify([(162, "Historical Market Data Service error message:HMDS query returned no data")], 0)[0] \
        == "NO_DATA"
    assert classify([(162, "Historical Market Data Service error message:Historical data request pacing violation")],
                    0)[0] == "PACING"
    assert classify([(354, "Requested market data is not subscribed.")], 0)[0] == "NOT_SUBSCRIBED"
    assert classify([(200, "No security definition has been found for the request")], 0)[0] == "NO_CONTRACT"
    assert classify([(321, "Error validating request.-'bW' : cause - Invalid whatToShow")], 0)[0] == "INVALID"


def test_grid_and_durations():
    end = datetime(2026, 12, 9, 22, 13, tzinfo=UTC)
    ends = grid_ends(end - timedelta(days=30), end, "5 mins")
    assert ends[0] == datetime(2026, 12, 9, 22, 10, tzinfo=UTC)
    assert all(e.weekday() == 0 and e.hour == 0 for e in ends[1:])          # Monday 00:00 UTC grid
    assert all(a - b == CHUNKS["5 mins"][0] for a, b in pairwise(ends[1:]))
    assert ends[-1] <= end - timedelta(days=30) + CHUNKS["5 mins"][0]
    assert ib_end(datetime(2026, 12, 9, 22, 10, tzinfo=UTC)) == "20261209-22:10:00" and ib_end(None) == ""
    assert covering_duration(datetime(2004, 11, 18, tzinfo=UTC), "1 day", end) == "23 Y"
    assert covering_duration(end - timedelta(days=10), "5 mins", end) == "12 D"


class _FakeConn:
    """Mimics ReadOnlyIB for the Fetcher: 5-min bars over 24h, with a pre-history cutoff."""

    port, server_version = 7497, 178

    def __init__(self, head):
        self.head, self.calls, self._h = head, [], None

    def on_error(self, h):
        self._h = h

    def isConnected(self):
        return True

    def reqHistoricalData(self, contract, endDateTime, durationStr, barSizeSetting, whatToShow, useRTH, formatDate,
                          timeout):
        self.calls.append((endDateTime, durationStr, whatToShow))
        end = datetime.strptime(endDateTime, "%Y%m%d-%H:%M:%S").replace(tzinfo=UTC)
        days = int(durationStr.split()[0])
        t, out = max(end - timedelta(days=days), self.head), []
        while t < end:
            out.append(_bar(t, 1, 1.1, 0.9, 1.0))
            t += timedelta(minutes=5)
        if not out:
            self._h(1, 162, "Historical Market Data Service error message:HMDS query returned no data", None)
        return out


def test_fetch_range_caches_grid_chunks(tmp_path, monkeypatch):
    now = datetime(2026, 12, 9, 22, 13, tzinfo=UTC)
    monkeypatch.setattr("ai_trader.data.ibkr.history.utc_now", lambda: now)
    conn = _FakeConn(head=now - timedelta(days=12))
    clk = _Clock()
    f = Fetcher(conn, Cache(tmp_path), Pacer(clock=clk, sleep=clk.sleep))
    st = f.fetch_range(object(), "123", "MIDPOINT", "5 mins", now - timedelta(days=30))
    assert st["status"] in ("OK", "EXHAUSTED") and st["requests"] >= 3
    Cache(tmp_path).register("X", 123, {})
    df = read("X", "MIDPOINT", "5 mins", as_of=now, root=tmp_path)
    assert df.index.min() == pd.Timestamp(now - timedelta(days=12)).floor("5min") or len(df) > 3000
    assert not df.index.duplicated().any()
    n_before = len(conn.calls)
    st2 = f.fetch_range(object(), "123", "MIDPOINT", "5 mins", now - timedelta(days=30))
    assert st2["cached"] >= 1 and len(conn.calls) - n_before < st["requests"]   # only the open chunk + gaps again


def test_pull_jobs_respect_probe():
    perm = {"results": {"GLD": {"tests": {"TRADES": {"1 day": {"status": "OK"}},
                                          "ADJUSTED_LAST": {"1 day": {"status": "NO_PERMISSION"}},
                                          "MIDPOINT": {"1 day": {"status": "OK"}, "5 mins": {"status": "OK"}},
                                          "BID_ASK": {"1 day": {"status": "OK"}, "5 mins": {"status": "NO_PERMISSION"}}},
                                "head": {"TRADES": {"first": "2004-11-18T14:30:00+00:00"}}}}}
    js = jobs(perm, ["GLD"], ["GLD"], 6, now=datetime(2026, 12, 9, tzinfo=UTC))
    kinds = {(j["what"], j["bar"]) for j in js}
    assert ("TRADES", "1 day") in kinds and ("ADJUSTED_LAST", "1 day") not in kinds
    assert ("MIDPOINT", "5 mins") in kinds and ("BID_ASK", "5 mins") not in kinds
    assert min(j["start"] for j in js if j["bar"] == "1 day").year == 2004


def test_summary_md():
    doc = {"results": {"GLD": {"spec": {"sec_type": "STK"}, "qualify": {"status": "OK"},
                               "tests": {"TRADES": {"1 day": {"status": "OK"}, "5 mins": {"status": "OK"}}},
                               "head": {"TRADES": {"first": "2004-11-18T14:30:00+00:00"}}},
                       "USDTWD": {"spec": {"sec_type": "CASH"}, "qualify": {"status": "NO_CONTRACT", "code": 200},
                                  "tests": {}, "head": {}}}}
    md = summary_md(doc)
    assert "TRADES ok/ok/-/- (2004-11-18)" in md and "contract: nocontract (200)" in md


def test_default_root_is_under_data():
    assert cache_mod.default_root().parts[-2:] == ("data", "ibkr")


def test_spec_validation():
    with pytest.raises(ValueError):
        Spec("OPT", "GLD")
