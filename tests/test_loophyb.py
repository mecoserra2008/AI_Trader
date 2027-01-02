"""LOOPHYB offline tests: the fast / slow cut, the hybrid ratios and flags, the in-memory swaps, event merging, the
AUD-LOOPH-HYB-F verdict and guards (no event-log query, no desk or log read)."""

import math
from datetime import datetime, timedelta, timezone

import pytest

from ai_trader.research.looph import common as LC
from ai_trader.research.looph import detector as LD
from ai_trader.research.looph import replay as LR
from ai_trader.research.loopaw import awake as A
from ai_trader.research.loophyb import audit as AU
from ai_trader.research.loophyb import common as C
from ai_trader.research.loophyb import hybrid as H

UTC = timezone.utc
T0 = datetime(2027, 2, 1, tzinfo=UTC)


def m(x):
    return timedelta(minutes=x)


def st_at(as_of, xs_age=240.0, tape_state="fresh", tape_age=5.0):
    return {"as_of": as_of.isoformat(), "xs_v3": {"state": "stale", "age_min": xs_age}, "geometry": {"state": "fresh", "age_min": 10.0},
            "feeds": {"state": "fresh", "age_min": 20.0}, "tape_loop": {"state": "unobserved"},
            "tape": {"state": tape_state, "age_min": tape_age}}


def test_fast_snap_uses_awake_and_slow_loop_uses_wall():
    as_of = T0 + m(300)
    hy = H.Hybrid(A.Clock([(T0 + m(100), T0 + m(280))]))                   # 3 h asleep
    r = hy.snap_ratio(st_at(as_of), "xs_v3")
    assert float(r) == 4.0 and r.fast and r.aw == pytest.approx(1.0) and not r.xinf
    # optx_fwd-like: loop cadence 3,600 s, output 86,400 s, output 2.5 days old -> slow, awake ratio = wall ratio
    lp = {"name": "optx_fwd", "state": "RED", "cadence_s": 3600, "outputs": [{"age_s": 2.5 * 86400, "cadence_s": 86400}]}
    lr = hy.loop_ratio(lp, as_of)
    assert float(lr) == pytest.approx(2.5) and not lr.fast and lr.aw == pytest.approx(2.5)
    # the loopcad arm reads the loop's own cadence field -> fast -> awake age
    lr2 = H.Hybrid(A.Clock([(T0 + m(100), T0 + m(280))]), classify="loopcad").loop_ratio(lp, as_of)
    assert lr2.fast and lr2.aw < float(lr2)
    # a loop with an hourly and a daily output is slow (largest output cadence), and counted as mixed
    lp3 = {"name": "mix", "state": "OK", "outputs": [{"age_s": 4 * 3600, "cadence_s": 3600}, {"age_s": 600, "cadence_s": 86400}]}
    assert not hy.loop_ratio(lp3, as_of).fast and hy.mixed["loop:mix"] == 1
    assert hy.loop_ratio({"name": "x", "state": "ENDED", "outputs": []}, as_of) is None
    assert hy.classes()["snap:xs_v3"] == {"fast": 1} and hy.classes()["loop:optx_fwd"] == {"slow": 1}


def test_funding_slow_and_feeds_fast():
    as_of = T0 + m(300)
    hy = H.Hybrid(A.Clock([(T0 + m(100), T0 + m(280))]))
    xs = {"tokens": [{"symbol": "BTCUSDT", "funding": {"last_ts": (as_of - timedelta(hours=20)).isoformat(), "interval_h": 8}}]}
    f = hy.funding_ratio(xs, as_of)
    assert float(f) == pytest.approx(2.5) and not f.fast and f.aw == pytest.approx(2.5)
    xs1 = {"tokens": [{"symbol": "BTCUSDT", "funding": {"last_ts": (as_of - timedelta(hours=4)).isoformat(), "interval_h": 1}}]}
    f1 = hy.funding_ratio(xs1, as_of)
    assert f1.fast and f1.aw == pytest.approx(1.0)                          # 4 h old, 3 h asleep, hourly interval
    assert hy.snap_ratio(st_at(as_of), "feeds").fast


def test_xinf_first_slot_only():
    wake = T0 + m(280)
    hy = H.Hybrid(A.Clock([(T0 + m(100), wake)]))
    bad = st_at(wake, tape_state="stale", tape_age=None)                    # status not ok -> looph's ratio is infinite
    r = hy.snap_ratio(bad, "tape")
    assert math.isinf(r) and r.fast and r.xinf
    r2 = hy.snap_ratio(st_at(wake + m(30), tape_state="stale", tape_age=None), "tape")
    assert math.isinf(r2) and not r2.xinf                                   # second slot: not exempt
    assert not H.Hybrid(A.Clock([(T0 + m(100), wake)]), xinf=False).snap_ratio(bad, "tape").xinf
    fl = hy.flags([r, r2, None], [0, 0, 0], set(), 1.5, 3)
    assert fl == [(False, False), (True, False), (False, False)]


def test_flags_fast_vs_slow_and_truth_on_wall():
    fast = H.HR(3.0, 1.0, True, False, 3600.0)
    slow = H.HR(3.0, 3.0, False, False, 86400.0)
    hy = H.Hybrid(A.Clock([]))
    fl = hy.flags([fast, slow, slow, 3.0], [0, 0, 3, 0], {1, 3}, 1.5, 3)
    # fast: awake 1.0 < 1.5; slow at an exempt slot: no; slow not exempt: yes (and log); untagged read as slow
    assert fl == [(False, False), (False, False), (True, True), (False, False)] and hy.untagged == 1
    assert LD.truth_runs([fast, fast, fast]) == [(0, 2)]                    # truth reads the wall value


def test_swap_restores():
    old = (LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select)
    hy = H.Hybrid(A.Clock([]))
    with H.swapped(C.save, hy, lambda *a: {7}):
        assert LD.exempt_indices([], [], 2) == {7} and LD.flags == hy.flags and LC.save is C.save
        assert LD.select([{"x": 1}]) == {"x": 1} and LR.snap_ratio == hy.snap_ratio
    assert (LR.G, LR.snap_ratio, LR.funding_ratio, LR.loop_ratio, LD.exempt_indices, LD.flags, LC.save, LD.select) == old
    with pytest.raises(RuntimeError), H.swapped(C.save, hy, lambda *a: set()):
        raise RuntimeError("boom")
    assert LD.flags is old[5] and LD.exempt_indices is old[4]


def test_events_merge_and_coverage():
    ev = [{"k": "kp506", "t": "2027-01-05T00:00:00Z"}, {"k": "kp506", "t": "2027-01-05T00:00:00Z"}, {"k": "kg1", "t": "2027-01-03T00:00:00Z", "a": "x"}]
    d = H._dedup(ev)
    assert len(d) == 2 and d[0]["k"] == "kg1" and d[1]["a"] == ""
    assert H.coverage_ok(d, AU.WINDOW[0]) and not H.coverage_ok(d[1:], AU.WINDOW[0]) and not H.coverage_ok([], AU.WINDOW[0])


def test_verdict_refusal_and_guards(tmp_path):
    assert AU.verdict([{"slots": 4, "latency": 2}], 3, 300.0)["verdict"] == "supports"
    assert AU.verdict([{"slots": 7, "latency": None}], 0, 300.0)["verdict"] == "contradicts"
    assert AU.verdict([{"slots": 4, "latency": 3}], 0, 300.0)["verdict"] == "inconclusive"
    assert AU.verdict([], 0, 300.0)["recall_clause"] == "data_failed"
    with pytest.raises(RuntimeError):
        AU.read(now=datetime(2027, 4, 6, 23, 59, tzinfo=UTC))
    assert AU.WINDOW == (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC))
    assert AU.READ_FROM == datetime(2027, 4, 7, tzinfo=UTC) and H.FAST_MAX_S == 3600.0 and H.SLOW_RULE == "kg1"
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "research" / "loopaw" / "x.json")
