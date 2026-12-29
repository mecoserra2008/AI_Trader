"""V1CFWD checks (offline, synthetic) and the BK-FC-L read guard."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.v1cfwd import checks as CK
from ai_trader.research.v1cfwd import common as CM
from ai_trader.research.v1cfwd import k1 as K1
from ai_trader.research.v1cfwd import later as LT

T = pd.Timestamp


def _trades() -> pd.DataFrame:
    return pd.DataFrame([
        {"sym": "AAA", "entry_ts": "x", "exit_ts": "x", "side": -1, "why": "stop", "r_net": -1.0, "exit_day": T("2026-12-24")},
        {"sym": "BBB", "entry_ts": "x", "exit_ts": "x", "side": 1, "why": "signal", "r_net": 7.0, "exit_day": T("2026-12-25")},
        {"sym": "CCC", "entry_ts": "x", "exit_ts": "x", "side": 1, "why": "end", "r_net": 3.0, "exit_day": T("2026-12-27")},
        {"sym": "DDD", "entry_ts": "x", "exit_ts": "x", "side": 1, "why": "signal", "r_net": 9.0, "exit_day": T("2026-12-20")},
    ])


def test_classify_exits_marks_open_position_rows_as_phantom():
    exits = [{"sym": "AAA", "day": "2026-12-24", "n_exit": 1.0, "r_exit": -1.0},
             {"sym": "BBB", "day": "2026-12-24", "n_exit": 1.0, "r_exit": 7.2},      # open on 12-24, closed on 12-25
             {"sym": "BBB", "day": "2026-12-25", "n_exit": 1.0, "r_exit": 7.0},
             {"sym": "CCC", "day": "2026-12-26", "n_exit": 1.0, "r_exit": 2.9},      # still open
             {"sym": "CCC", "day": "2026-12-27", "n_exit": 1.0, "r_exit": 3.0}]      # the walk's 'end' row is not a trade
    st = [r["status"] for r in K1.classify_exits(exits, _trades())]
    assert st == ["closed", "phantom", "closed", "phantom", "phantom"]


def test_classify_exits_revised_r():
    exits = [{"sym": "BBB", "day": "2026-12-25", "n_exit": 1.0, "r_exit": 6.5}]
    assert K1.classify_exits(exits, _trades())[0]["status"] == "closed_revised"


def test_k1_closed_only_excludes_open_and_pre_start():
    r = K1.k1_closed(_trades())
    assert r["trades"] == 2 and r["mean_R"] == pytest.approx(3.0) and r["fires"] is False
    bad = pd.DataFrame([{"sym": "A", "entry_ts": "x", "exit_ts": "x", "side": 1, "why": "stop", "r_net": -1.0,
                         "exit_day": T("2026-12-24") + pd.Timedelta(days=i % 50)} for i in range(120)])
    r = K1.k1_closed(bad)
    assert r["trades"] >= 100 and r["fires"] is True


def test_marked_by_rule_and_classification():
    pos = {T("2026-12-20"), T("2026-12-21")}
    assert CK.marked_by_rule(pos, T("2026-12-19")) and CK.marked_by_rule(pos, T("2026-12-21"))
    assert not CK.marked_by_rule(pos, T("2026-12-22"))
    fam = {f"2026-12-{d:02d}": True for d in range(23, 29)}
    fam["2026-12-26"] = False
    days = [T("2026-12-22"), T("2026-12-25"), T("2026-12-27")]
    rows = CK.classify_missing(days, pos, T("2026-12-21"), fam)
    assert rows[0]["cause"] == "flat (true zero)"                 # cycles 12-23..12-25 ok, flat
    assert rows[1]["cause"] == "producer failure"                  # the 12-26 cycle failed
    assert rows[2]["cause"].startswith("not yet due")              # 12-30 cycle has not run


def test_family_ok_by_date_requires_every_cycle_of_the_day():
    cyc = [{"ts": "2026-12-24T23:39:00+00:00", "runs": [{"family": "WS16-SPEC", "ok": True}], "failed": []},
           {"ts": "2026-12-25T23:39:00+00:00", "runs": [{"family": "WS16-SPEC", "ok": True}], "failed": []},
           {"ts": "2026-12-25T23:59:00+00:00", "runs": [{"family": "WS16-SPEC", "ok": False}], "failed": ["WS16-SPEC"]},
           {"ts": "2026-12-26T23:39:00+00:00", "runs": [{"family": "TRENDSR-FUT", "ok": True}], "failed": []}]
    ok = CM.family_ok_by_date(cyc)
    assert ok == {"2026-12-24": True, "2026-12-25": False, "2026-12-26": False}


def test_coverage_windows_need_counts():
    days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    pos = {"A": set(days), "B": set(days[::2]), "C": set()}       # B: a position every other day -> always marked (look 2)
    first = {c: days[0] for c in pos}
    r1 = CK.coverage_windows(pos, first, days[0], days[-1], 182, 2, ("A", "B", "C"))
    r3 = CK.coverage_windows(pos, first, days[0], days[-1], 182, 3, ("A", "B", "C"))
    assert r1["pass_share"] == 1.0 and r3["pass_share"] == 0.0


def test_power_closed_form():
    assert CK.power(0.0, 182) == pytest.approx(0.1492, abs=1e-3)
    assert CK.power(1.0, 364) > CK.power(1.0, 182) > CK.power(0.5, 182)


def test_finalisation_schedule_waits_three_days_for_flat_stream():
    lm = {"a": T("2026-12-28"), "flat": T("2026-12-25")}
    sched = CK.finalisation_schedule(lm, [T("2026-12-26"), T("2026-12-27")], T("2026-12-29"), cycles=2)
    assert sched[0]["finalised"] == [{"day": "2026-12-26", "missing": ["flat"]}]
    assert sched[1]["finalised"][0]["day"] == "2026-12-27"


def test_producer_coverage_counts_flat_days_when_family_ran():
    rows = [{"day": f"2027-01-{d:02d}", "missing": ["S1"]} for d in range(1, 11)]
    fam = {"F": {f"2027-01-{d:02d}": True for d in range(1, 20)}}
    budget = {"S1": 0.5, "S2": 0.5}
    r = CK.producer_coverage(rows, fam, {"S1": "F", "S2": "F"}, budget)
    assert r["per_stream"] == {"S1": 1.0, "S2": 1.0}
    r0 = CK.producer_coverage(rows, {}, {"S1": "F", "S2": "F"}, budget)
    assert r0["per_stream"]["S1"] == 0.0 and r0["budget_share_with_80pct_days"] == 0.5


def test_bk_fc_l_guard_refuses_before_date_missing_row_and_hash():
    rows = [{"day": "2027-12-25", "v1c_raw": 0.0}]
    with pytest.raises(RuntimeError, match="refused before"):
        LT.guard(datetime(2027, 12, 28, 23, 59, tzinfo=UTC), rows, {"code_sha256": {}})
    with pytest.raises(RuntimeError, match="not finalised"):
        LT.guard(datetime(2027, 12, 30, tzinfo=UTC), [{"day": "2027-12-24", "v1c_raw": 0.0}], {"code_sha256": {}})
    with pytest.raises(RuntimeError, match="hash mismatch"):
        LT.guard(datetime(2027, 12, 30, tzinfo=UTC), rows, {"code_sha256": {"src/ai_trader/research/bookv1/v1c.py": "0" * 64}})
    LT.guard(datetime(2027, 12, 30, tzinfo=UTC), rows, {"code_sha256": {}})


def test_bk_fc_l_read_refuses_now():
    with pytest.raises(RuntimeError):
        LT.read(datetime(2026, 12, 29, tzinfo=UTC))


def test_bk_fc_l_verdict_rule():
    rng = np.random.default_rng(1)
    days = pd.date_range(LT.START, LT.LAST_DAY, freq="D")
    assert len(days) == 364
    good = [{"day": str(d.date()), "v1c_raw": float(x)} for d, x in zip(days, 0.002 + 0.004 * rng.standard_normal(len(days)), strict=True)]
    assert LT.verdict(good, 1.0)["verdict"] == "supports"
    assert LT.verdict(good, 0.6)["verdict"] == "inconclusive"         # coverage clause fails
    bad = [dict(r, v1c_raw=-r["v1c_raw"]) for r in good]
    assert LT.verdict(bad, 1.0)["verdict"] == "contradicts"
    assert LT.DD_LIMIT == pytest.approx(0.1516795, abs=1e-7)


def test_prime_entries_open_at_first_markable_cycle_and_flat_coin_gets_no_mark():
    idx = pd.date_range("2026-10-01", "2026-12-25", freq="D")
    series = {"WS16|spec_a|XRPUSDT": pd.Series(0.1, index=idx), "WS16|spec_a|ZECUSDT": None}
    r = CK.prime_entries_replay(series)
    assert r["2026-12-28"]["entries_open"] is False and r["2026-12-28"]["new_entries"] == []
    assert r["2026-12-29"]["entries"] == {"WS16|spec_a|XRPUSDT": "2026-12-28"}
    assert r["2026-12-29"]["marks_written"] == []                     # series ends 12-25 (flat): no mark


def test_frozen_hashes_unchanged():
    if not all(f.exists() for f in CM.FROZEN_SPECS):
        pytest.skip("frozen specs not on this machine")
    fh = CM.frozen_hashes()
    assert all(not v["mismatch"] for v in fh.values()), fh
