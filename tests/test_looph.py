"""Offline tests for LOOPH (detector, replay helpers, audit rule); no desk, log, lake or network access."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ai_trader.research.looph import audit as A
from ai_trader.research.looph import detector as D
from ai_trader.research.looph import replay as R

UTC = timezone.utc
T0 = datetime(2026, 12, 20, 20, 0, tzinfo=UTC)


def test_patterns_and_attribution():
    assert D.pattern_level("## Cross-section v3 (context only): not run (RuntimeError: x)") == 1
    assert D.pattern_level("### 2026-12-31T01:17:18Z free disk 6 GB < 22: not starting") == 2
    assert D.pattern_level("another run holds the lock; skipping") == 3
    assert D.pattern_level('{"skipped": [], "x": 1}') is None
    assert D.pattern_level("all good") is None
    assert D.attribute("## Cross-section v3 (context only): not run (x)", "live_nn") == "xs_v3"
    assert D.attribute("## v2 shadow: not run (PermissionError)", "live_nn") == "live_nn/v2 shadow"
    assert D.attribute("free disk 6 GB: not starting", "gx_rec") == "gx_rec"


def _log(n_bad: int, start=T0):
    out = []
    for h in range(6):
        out.append(f"### {(start + timedelta(hours=h)).strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
        out.append("## Next hour ...\n")
        if 2 <= h < 2 + n_bad:
            out.append("## Cross-section v3 (context only): not run (RuntimeError: xs_v3 code hash mismatch)\n")
        out.append("### exit 0\n")
    return out


def test_parse_runs_and_consecutive():
    runs = D.parse_runs(_log(3), "live_nn")
    assert len(runs) == 6 and all(r["exit"] == 0 for r in runs)
    st = [r["start"] for r in runs]
    at = lambda h: T0 + timedelta(hours=h, minutes=9)
    assert D.consecutive(runs, st, at(1), "xs_v3", 1, 10800) == 0
    assert D.consecutive(runs, st, at(2), "xs_v3", 1, 10800) == 1
    assert D.consecutive(runs, st, at(4), "xs_v3", 1, 10800) == 3
    assert D.consecutive(runs, st, at(5), "xs_v3", 1, 10800) == 0
    assert D.consecutive(runs, st, at(30), "xs_v3", 1, 10800) == 0       # latest run outside the window


def test_truth_runs_episodes_and_latency():
    r = [0.5, 0.6, 1.7, 2.5, 3.0, 3.5, 0.4, 2.5, None, 2.5, 0.5]
    assert D.truth_runs(r) == [(3, 5)]
    c = [0] * len(r)
    ev = D.evaluate(r, c, set(), 1.5, 3)
    assert ev["latency"] == [-1]                                         # k 1.5 flags one slot early
    assert len(ev["false"]) == 2                                         # the isolated 2.5 slots
    ev2 = D.evaluate(r, c, {7, 9}, 2.0, 3)                               # exempted slots
    assert ev2["latency"] == [0] and ev2["false"] == []


def test_exempt_after_asleep_gap_only():
    times = [T0, T0 + timedelta(minutes=30), T0 + timedelta(hours=6), T0 + timedelta(hours=6, minutes=30), T0 + timedelta(hours=7)]
    assert D.exempt_indices(times, [], 2) == {2, 3}
    awake = [T0 + timedelta(hours=h, minutes=3) for h in range(1, 6)]
    assert D.exempt_indices(times, awake, 2) == set()


def test_planted_latency_and_select():
    assert D.planted_latency(3600, 2.0, draws=200) == 0
    assert D.planted_latency(86400, 3.0, draws=200) > 2
    assert D.planted_latency(600, 1.5, draws=200) <= 0
    rows = [{"cfg": {"k": 2.0, "m": 1, "P": 1, "E": 1}, "admissible": True, "false_rate": 0.3, "sum_latency": 0},
            {"cfg": {"k": 1.5, "m": 3, "P": 1, "E": 2}, "admissible": True, "false_rate": 0.2, "sum_latency": -1},
            {"cfg": {"k": 3.0, "m": 3, "P": 1, "E": 2}, "admissible": False, "false_rate": 0.1, "sum_latency": 0}]
    assert D.select(rows)["cfg"]["k"] == 1.5
    assert D.FROZEN == {"k": 1.5, "m": 3, "P": 1, "E": 2}


def test_log_prefix_and_loop_ratio():
    assert R.log_prefix("logs/altwk_fwd_20261231.log") == "logs/altwk_fwd_*"
    assert R.log_prefix("logs/v1c_k1_202612.log") == "logs/v1c_k1_*"
    assert R.log_prefix("logs/vol_ml_forward.log") == "logs/vol_ml_forward.log"
    assert R.loop_ratio({"state": "OK", "outputs": [{"age_s": 1800, "cadence_s": 900}, {"age_s": -1, "cadence_s": 60}]}) == 2.0
    assert R.loop_ratio({"state": "ENDED", "outputs": [{"age_s": 1, "cadence_s": 1}]}) is None


def test_audit_rule_and_refusal():
    ok = [{"slots": 10, "latency": 0}]
    assert A.verdict(ok, 5, 600.0)["verdict"] == "supports"
    assert A.verdict([], 5, 600.0)["recall_clause"] == "data_failed"
    assert A.verdict([], 5, 600.0)["verdict"] == "inconclusive"
    assert A.verdict([{"slots": 6, "latency": None}], 0, 600.0)["verdict"] == "contradicts"
    assert A.verdict([{"slots": 4, "latency": 3}], 0, 600.0)["verdict"] == "inconclusive"
    assert A.verdict(ok, 900, 600.0)["verdict"] == "contradicts"          # lower bound above 1 per week
    with pytest.raises(RuntimeError):
        A.read(datetime(2027, 4, 6, tzinfo=UTC))
