"""LOOPAW offline tests: the awake clock, the awake ratios, the in-memory swaps, the AUD-LOOPH-AWAKE-F verdict and guards
(no event-log query, no desk or log read)."""

import math
from datetime import datetime, timedelta, timezone

import pytest

from ai_trader.research.looph import common as LC
from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR
from ai_trader.research.loopaw import audit as AU
from ai_trader.research.loopaw import awake as A
from ai_trader.research.loopaw import common as C

UTC = timezone.utc
T0 = datetime(2027, 2, 1, tzinfo=UTC)


def m(x):
    return timedelta(minutes=x)


def test_asleep_intervals_rules():
    ts = [T0, T0 + m(30), T0 + m(90.5), T0 + m(120), T0 + m(300)]       # gaps 30, 60.5, 29.5, 180
    assert A.asleep_intervals(ts, "main") == [(T0 + m(30), T0 + m(90.5)), (T0 + m(120), T0 + m(300))]
    assert A.asleep_intervals(ts, "thr3") == [(T0 + m(120), T0 + m(300))]
    assert A.asleep_intervals(ts, "excess")[1] == (T0 + m(150), T0 + m(300))
    assert A.asleep_intervals([T0, T0 + m(60)], "main") == []           # exactly 2 x cadence is awake


def test_clock_overlap_and_ratio():
    ck = A.Clock([(T0, T0 + m(120)), (T0 + m(200), T0 + m(260))])
    assert ck.asleep_s(T0 - m(30), T0 + m(30)) == 1800
    assert ck.asleep_s(T0 + m(100), T0 + m(300)) == (20 + 60) * 60
    assert ck.asleep_s(T0 + m(130), T0 + m(190)) == 0
    # an hourly artefact 3 h old at T0 + 150 min: 2 h of it asleep -> awake ratio 1
    r = ck.ratio(3.0, 3600.0, T0 + m(150))
    assert float(r) == 3.0 and r.aw == pytest.approx(1.0)
    assert ck.ratio(1.0, 3600.0, T0 + m(190)) == 1.0 and not hasattr(ck.ratio(1.0, 3600.0, T0 + m(190)), "aw")
    assert ck.ratio(None, 3600.0, T0) is None and math.isinf(ck.ratio(float("inf"), 3600.0, T0))
    assert A.Clock([]).ratio(2.5, 60.0, T0) == 2.5


def test_flags_awake_truth_on_wall():
    r = [A.AR(3.0, 1.0), A.AR(3.0, 1.0), A.AR(3.0, 2.0), None]
    fl = A.flags_awake(r, [0, 0, 3, 0], set(), 1.5, 3)
    assert fl == [(False, False), (False, False), (True, True), (False, False)]
    assert LD.truth_runs(r) == [(0, 2)]                                    # truth reads the wall value
    assert LD.evaluate(r, [0, 0, 0, 0], set(), 1.5, 3)["latency"] == [0]  # unswapped: looph's flags read the wall value
    with A.swapped(C.save, clk=A.Clock([])):
        ev = LD.evaluate(r, [0, 0, 0, 0], set(), 1.5, 3)
        ev0 = LD.evaluate([A.AR(3.0, 1.0)] * 3 + [None], [0] * 4, set(), 1.5, 3)
    assert ev["latency"] == [2] and ev["false"] == []                       # flagged at the run's third slot (awake 2.0 > 1.5)
    assert ev0["latency"] == [None]                                        # the awake clock can miss a wall-clock truth run


def test_snap_and_loop_ratios():
    as_of = T0 + m(300)
    ck = A.Clock([(T0 + m(100), T0 + m(280))])                            # 3 h asleep
    st = {"as_of": as_of.isoformat(), "xs_v3": {"state": "stale", "age_min": 240.0}, "feeds": {"state": "fresh", "age_min": -5.0},
          "tape_loop": {"state": "unobserved"}, "tape": {"state": "fresh", "age_min": 5.0}}
    r = A.snap_ratio(st, "xs_v3", ck)
    assert float(r) == 4.0 and r.aw == pytest.approx(1.0)
    assert A.snap_ratio(st, "feeds", ck) == pytest.approx(5 / 30)          # negative feeds age: unchanged
    assert A.snap_ratio(st, "tape", ck) == pytest.approx(0.5)              # 5 min of 10, nothing asleep
    lp = {"state": "GREEN", "outputs": [{"age_s": 4 * 3600, "cadence_s": 3600}, {"age_s": 600, "cadence_s": 600}]}
    lr = A.loop_ratio(lp, as_of, ck)
    assert float(lr) == 4.0 and lr.aw == pytest.approx(1.0)
    assert A.loop_ratio({"state": "ENDED", "outputs": []}, as_of, ck) is None


def test_swap_restores():
    old = (LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select)
    with A.swapped(C.save, clk=A.Clock([])):
        assert LD.exempt_indices([], [], 2) == set() and LD.flags is A.flags_awake and LC.save is C.save
        assert LD.select([{"x": 1}]) == {"x": 1} and LR.G.slot_status is not old[0].slot_status
    assert (LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select) == old
    with pytest.raises(RuntimeError), A.swapped(C.save, exempt_fn=lambda *a: {1}):
        assert LD.exempt_indices([], [], 2) == {1}
        raise RuntimeError("boom")
    assert LD.exempt_indices is old[4] and LD.flags is old[5]


def test_verdict_and_refusal(tmp_path):
    tr = [{"slots": 4, "latency": 0}]
    assert AU.verdict(tr, 3, 300.0)["verdict"] == "supports"
    assert AU.verdict([{"slots": 7, "latency": None}], 0, 300.0)["verdict"] == "contradicts"
    assert AU.verdict([{"slots": 4, "latency": 3}], 0, 300.0)["verdict"] == "inconclusive"
    assert AU.verdict([], 0, 300.0)["recall_clause"] == "data_failed"
    assert AU.verdict(tr, 60, 20.0)["verdict"] == "contradicts"
    with pytest.raises(RuntimeError):
        AU.read(now=datetime(2027, 4, 6, 23, 59, tzinfo=UTC))
    assert AU.WINDOW == (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC))
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
