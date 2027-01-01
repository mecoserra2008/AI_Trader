"""LOOPW offline tests: the event-log wake rule, the in-memory swap, the AUD-LOOPH-EV-F verdict and guards (no event-log
query, no desk or log read)."""

from datetime import datetime, timedelta, timezone

import pytest

from ai_trader.research.looph import common as LC
from ai_trader.research.looph import detector as LD
from ai_trader.research.loopw import audit as A
from ai_trader.research.loopw import common as C
from ai_trader.research.loopw import replay as R
from ai_trader.research.loopw import wake as W

UTC = timezone.utc
T0 = datetime(2027, 2, 1, tzinfo=UTC)


def iso(t):
    return t.isoformat().replace("+00:00", "Z")


def slots_with_gap(gap_min=240):
    """30-min slots, one gap of gap_min minutes after slot 3."""
    ts = [T0 + timedelta(minutes=30 * i) for i in range(4)]
    t = ts[-1] + timedelta(minutes=gap_min)
    ts += [t + timedelta(minutes=30 * i) for i in range(4)]
    return ts


def test_gap_rule_share_boot_and_arms():
    a, b = T0, T0 + timedelta(hours=4)
    half = [(a, a + timedelta(hours=2))]
    small = [(a, a + timedelta(minutes=10))]
    assert W.gap_asleep(a, b, half, [], "main")                  # exactly 50 %
    assert not W.gap_asleep(a, b, small, [], "main")
    assert W.gap_asleep(a, b, small, [], "any")
    assert W.gap_asleep(a, b, [], [a + timedelta(hours=1)], "main")   # boot inside
    assert not W.gap_asleep(a, b, [], [a], "main")                   # boot on the edge is not inside
    assert W.gap_asleep(a, b, [], [], "union", live_nn_inside=0)     # live_nn rule says asleep
    assert not W.gap_asleep(a, b, [], [], "union", live_nn_inside=4)


def test_exempt_reads_event_log_not_live_nn():
    ts = slots_with_gap(240)
    gap_a, gap_b = ts[3], ts[4]
    ev = [{"k": "kp506", "t": iso(gap_a + timedelta(minutes=5)), "a": "", "b": ""},
          {"k": "kp507", "t": iso(gap_b - timedelta(minutes=5)), "a": "", "b": ""}]
    live_nn = [gap_a + timedelta(minutes=60 * i) for i in range(1, 4)]   # scheduled runs fired during standby
    assert LD.exempt_indices(ts, live_nn, 2) == set()                     # looph's proxy reads it awake
    assert W.make_exempt(ev, "main")(ts, live_nn, 2) == {4, 5}
    assert W.make_exempt(ev, "main")(ts, live_nn, 0) == set()
    assert W.make_exempt([], "main")(ts, live_nn, 2) == set()


def test_kp42_and_kg1_intervals():
    a = T0
    ev = [{"k": "kp42", "t": iso(a), "a": "", "b": ""}, {"k": "kp107", "t": iso(a + timedelta(hours=1)), "a": "", "b": ""},
          {"k": "kg1", "t": iso(a + timedelta(hours=5)), "a": iso(a + timedelta(hours=1)), "b": iso(a + timedelta(hours=5))},
          {"k": "kg1", "t": iso(a + timedelta(hours=6)), "a": iso(a + timedelta(hours=6)), "b": iso(a + timedelta(hours=6, minutes=1))}]
    assert [iv["kind"] for iv in W.intervals(ev, [], "kp42")] == ["sleep42"]
    assert W.intervals(ev, [], "main") == []
    kg = W.intervals(ev, [], "kg1")
    assert [iv["kind"] for iv in kg] == ["clock_jump"]                    # the 1-min jump is below KG1_MIN
    assert kg[0]["b"] - kg[0]["a"] == timedelta(hours=4)


def test_swap_restores_and_redirects():
    old_ex, old_save = LD.exempt_indices, LC.save
    with R.swapped(lambda *a: {1}):
        assert LD.exempt_indices([], [], 2) == {1}
        assert LC.save is C.save
    assert LD.exempt_indices is old_ex and LC.save is old_save
    with pytest.raises(RuntimeError), R.swapped(lambda *a: set()):
        raise RuntimeError("boom")
    assert LD.exempt_indices is old_ex and LC.save is old_save


def test_verdict():
    tr_ok = [{"slots": 4, "latency": 0}]
    assert A.verdict(tr_ok, 3, 5, 300.0)["verdict"] == "supports"
    assert A.verdict(tr_ok, 5, 5, 300.0)["verdict"] == "inconclusive"     # not fewer than AUD-LOOPH-F's
    assert A.verdict(tr_ok, 6, 5, 300.0)["verdict"] == "contradicts"      # more than AUD-LOOPH-F's
    assert A.verdict([{"slots": 7, "latency": None}], 0, 3, 300.0)["verdict"] == "contradicts"
    assert A.verdict([{"slots": 4, "latency": 3}], 0, 3, 300.0)["verdict"] == "inconclusive"
    assert A.verdict([], 0, 3, 300.0)["recall_clause"] == "data_failed"
    assert A.verdict([], 0, 3, 300.0)["verdict"] == "inconclusive"
    assert A.verdict(tr_ok, 60, 90, 20.0)["verdict"] == "contradicts"     # lower bound > 1 per producer-week


def test_read_refuses_and_coverage():
    with pytest.raises(RuntimeError):
        A.read(now=datetime(2027, 4, 6, 23, 59, tzinfo=UTC))
    ev = [{"k": "kp506", "t": "2027-01-03T10:00:00Z"}, {"k": "el6005", "t": "2027-02-01T00:00:00Z"}]
    assert A.coverage_ok(ev)
    assert not A.coverage_ok(ev[1:])
    assert not A.coverage_ok([])
    assert A.WINDOW == (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC))


def test_classify_and_guard(tmp_path):
    labels = ["d/0000", "d/0030", "d/0500", "d/0530", "d/0600"]
    gaps = [{"after": "d/0030", "next": "d/0500", "standby_share": 0.9, "ev_asleep": True}]
    out = R.classify([{"producer": "p", "first": "d/0530", "last": "d/0530"}, {"producer": "p", "first": "d/0600", "last": "d/0600"}], gaps, labels)
    assert out[0]["gap"]["next"] == "d/0500" and out[0]["standby_ge_50"]
    assert out[1]["gap"] is None
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
