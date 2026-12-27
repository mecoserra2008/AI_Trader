"""FOMCW (offline, synthetic files; block FOMCW, registered 50c73bc): the reader refuses a real read before 2027-12-31, the
frozen 2027 weeks and FOMC weeks, the one-sided Fisher helper and the verdict rule, point-in-time marks, complete-week
coverage, moved / cancelled meetings, and a dry run that reproduces a known table without touching 2027 rows."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.futtail import fomcw_reread as R


def _events(path: Path, dates_2027=R.FOMC_2027, past=("2021-03-17", "2021-06-16", "2021-09-22")) -> Path:
    s = [pd.Timestamp(f"{d} 18:00", tz="UTC") for d in list(past) + [str(x) for x in dates_2027]]
    df = pd.DataFrame({"kind": "fomc", "name": "FOMC", "scheduled_ts": s, "schedule_known_ts": [x - pd.Timedelta(days=30) for x in s],
                       "source": "test"})
    df = pd.concat([df, pd.DataFrame({"kind": ["cpi"], "name": ["CPI"], "scheduled_ts": [pd.Timestamp("2027-02-10 13:30", tz="UTC")],
                                      "schedule_known_ts": [pd.Timestamp("2027-01-01", tz="UTC")], "source": ["test"]})])
    df.to_parquet(path)
    return path


def _marks(path: Path, bad_mondays=(), value=-0.004, skip_days=(), first_seen=None, missing_days=()) -> Path:
    days = pd.date_range("2026-12-27", "2027-12-30", freq="D")
    bad = {pd.Timestamp(m) for m in bad_mondays}
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for d in days:
            if d in {pd.Timestamp(x) for x in skip_days}:
                continue
            mon = d - pd.Timedelta(days=d.day_of_week)
            v = value if mon in bad else 0.0005
            fs = first_seen or (d + pd.Timedelta(days=1)).isoformat() + "+00:00"
            miss = [R.FUT_STREAM] if d in {pd.Timestamp(x) for x in missing_days} else []
            f.write(json.dumps({"day": str(d.date()), "v1c_raw": v, "v1c_ov": v, "missing": miss, "first_seen": fs}) + "\n")
    return path


def test_refuses_before_read_date(tmp_path):
    with pytest.raises(RuntimeError):
        R.reread(datetime(2027, 12, 30, 23, 59, tzinfo=UTC), marks_path=tmp_path / "none.jsonl", events_path=_events(tmp_path / "e.parquet"))


def test_frozen_weeks_and_fomc_weeks():
    assert len(R.WEEKS) == 52 and R.WEEKS[0] == pd.Timestamp("2026-12-28") and R.WEEKS[-1] == pd.Timestamp("2027-12-20")
    f = R.flag_weeks(R.WEEKS, pd.DatetimeIndex([pd.Timestamp(d) for d in R.FOMC_2027]))
    assert f.sum() == 8
    assert [str(m.date()) for m in R.WEEKS[f]][:2] == ["2027-01-25", "2027-03-15"]
    assert all(pd.Timestamp(d).day_of_week == 2 for d in R.FOMC_2027)


def test_fisher_and_verdict():
    from scipy.stats import fisher_exact

    tab = [[4, 4], [2, 42]]
    st = R.fisher(tab)
    assert st["p_greater"] == pytest.approx(fisher_exact(tab, alternative="greater")[1])
    assert st["p_bad_fomc"] == 0.5 and st["p_bad_other"] == pytest.approx(2 / 44)
    assert R.verdict(st) == "supports"
    st0 = R.fisher([[1, 7], [4, 40]])
    assert R.verdict(st0) == "inconclusive" and R.label("inconclusive", st0) == "inconclusive (right sign, not significant)"
    st1 = R.fisher([[0, 8], [6, 38]])
    assert st1["haldane"] and R.verdict(st1) == "inconclusive" and R.label("inconclusive", st1) == "inconclusive, no sign of the lead"
    cov = R.fisher([[4, 1], [2, 42]])              # 5 FOMC weeks < MIN_FOMC
    assert R.verdict(cov) == "inconclusive" and R.label("inconclusive", cov) == "inconclusive (coverage)"


def test_read_supports_on_synthetic_effect(tmp_path):
    ev = _events(tmp_path / "e.parquet")
    fomc_mondays = [str(m.date()) for m in R.WEEKS[R.flag_weeks(R.WEEKS, pd.DatetimeIndex([pd.Timestamp(d) for d in R.FOMC_2027]))]]
    marks = _marks(tmp_path / "m.jsonl", bad_mondays=fomc_mondays[:4] + ["2027-02-01"])
    out = R.reread(datetime(2028, 1, 2, tzinfo=UTC), marks_path=marks, events_path=ev)
    r = out["H-FOMCW-1"]
    assert out["weeks_used"] == 52 and r["table"] == [[4, 4], [1, 43]] and r["verdict"] == "supports"
    assert out["bad_weeks_fomc"] == fomc_mondays[:4]


def test_point_in_time_and_coverage(tmp_path):
    ev = _events(tmp_path / "e.parquet")
    late = _marks(tmp_path / "late.jsonl", first_seen="2028-02-01T00:00:00+00:00")
    out = R.reread(datetime(2028, 1, 2, tzinfo=UTC), marks_path=late, events_path=ev)
    assert out["weeks_complete"] == 0 and out["H-FOMCW-1"]["verdict"] == "inconclusive"
    # one missing day drops its week; FUT-missing days keep the week (official series) and are counted
    gaps = _marks(tmp_path / "gaps.jsonl", skip_days=("2027-01-27", "2027-03-16", "2027-04-28"), missing_days=("2027-06-08",))
    out = R.reread(datetime(2028, 1, 2, tzinfo=UTC), marks_path=gaps, events_path=ev)
    assert out["weeks_complete"] == 49 and out["H-FOMCW-1"]["n_fomc"] == 5
    assert out["H-FOMCW-1"]["label"] == "inconclusive (coverage)" and out["fut_missing_weeks"] == {"fomc": 1, "other": 0}


def test_moved_meeting_dropped_from_both_groups(tmp_path):
    moved = tuple(d for d in R.FOMC_2027 if str(d) != "2027-03-17") + (pd.Timestamp("2027-03-31").date(),)
    ev = _events(tmp_path / "e.parquet", dates_2027=moved)
    out = R.reread(datetime(2028, 1, 2, tzinfo=UTC), marks_path=_marks(tmp_path / "m.jsonl"), events_path=ev)
    assert out["schedule_dropped"] == ["2027-03-17"] and out["schedule_extra"] == ["2027-03-31"]
    assert out["weeks_used"] == 50 and out["H-FOMCW-1"]["n_fomc"] == 7


def test_dry_run_reproduces_known_table_without_2027(tmp_path):
    rng = np.random.default_rng(3)
    idx = pd.date_range("2021-01-01", "2026-12-22", freq="D")
    v = pd.Series(rng.normal(0.0004, 0.004, len(idx)), index=idx)
    pd.DataFrame({"v1c": v}).to_parquet(tmp_path / "v.parquet")
    ev = _events(tmp_path / "e.parquet")
    w, thr = R.SQ.bad_weeks(v)
    iw = w[(w["seg"] == "IS") & (w.index >= R.IS_FROM)]
    flags = R.is_fomc_flags(iw.index, R.fomc_events(ev))
    want = R.table(iw["bad"].to_numpy(), flags)
    # a 2027 row with a poison value: the dry run must never read it
    with (tmp_path / "m.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"day": "2026-12-27", "v1c_raw": 0.001, "missing": [], "first_seen": "2026-12-28T00:00:00+00:00"}) + "\n")
        f.write(json.dumps({"day": "2027-01-05", "v1c_raw": "poison", "missing": [], "first_seen": "2027-01-06T00:00:00+00:00"}) + "\n")
    out = R.pipeline_check(tmp_path / "v.parquet", ev, tmp_path / "m.jsonl", expected_table=want, expected_thr=thr, expected_p=None)
    assert out["is_table_ok"] and out["thr_ok"] and out["marks_rows_2026"] == 1
    assert sum(map(sum, out["is_table"])) == len(iw) and flags.sum() == 3
    assert not any("2027" in k for k in out if k not in ("weeks_2027", "fomc_weeks_2027", "schedule_2027_kept", "schedule_2027_dropped",
                                                          "schedule_2027_extra"))


@pytest.mark.skipif(not (R.V1C_DAILY.exists() and R.EVENTS.exists()), reason="local research files not present")
def test_real_dry_run_reproduces_futtail():
    out = R.reread(datetime(2026, 12, 27, tzinfo=UTC), dry_run=True)
    assert out["all_ok"] and out["is_table"] == [[9, 35], [20, 222]]
