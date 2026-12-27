"""Offline tests for o6fomc.p2_reread (block P2REREAD): synthetic events file and synthetic hourly perps, no lake access."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.research.o6fomc import events as EV
from ai_trader.research.o6fomc import p2_reread as R

PAST = [(date(2024, 1, 31), 19), (date(2024, 6, 12), 18), (date(2024, 12, 18), 19), (date(2025, 3, 19), 18),
        (date(2025, 7, 30), 18), (date(2026, 1, 28), 19), (date(2026, 7, 29), 18), (date(2026, 12, 9), 19)]
T0, T1 = datetime(2023, 11, 1, tzinfo=UTC), datetime(2028, 1, 5, tzinfo=UTC)
SIG = 0.005


def events_file(tmp_path, dates_2027=R.DATES_2027):
    rows = [{"kind": "fomc", "name": "FOMC decision", "scheduled_ts": datetime(d.year, d.month, d.day, h, tzinfo=UTC),
             "schedule_known_ts": datetime(d.year, d.month, d.day, h, tzinfo=UTC) - timedelta(days=30),
             "source": "synthetic"} for d, h in [*PAST, *dates_2027]]
    p = tmp_path / "events.parquet"
    pl.DataFrame(rows).write_parquet(p)
    return p


def perps(k_past: float = 0.0, k_2027: float = 0.0, seed: int = 7):
    """Random-walk hourly opens with a planted drift of k sigma-units over the 24 h before each statement."""
    rng = np.random.default_rng(seed)
    ms = np.arange(R._ms(T0), R._ms(T1), EV.H_MS, dtype=np.int64)
    out = {}
    for c in R.COINS:
        r = rng.normal(0.0, SIG, len(ms) - 1)
        for d, h in [*PAST, *R.DATES_2027]:
            ts = EV.ms_of(d, h)
            j1 = int(np.searchsorted(ms, ts))
            k = k_2027 if d.year == 2027 else k_past
            r[j1 - 24: j1] += k * SIG * math.sqrt(24) / 24
        out[c] = R.make_perp(ms, 30000.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)])))
    return out


def test_refuses_before_read_date():
    with pytest.raises(RuntimeError):
        R.reread(datetime(2027, 12, 30, 23, 59, tzinfo=UTC))
    with pytest.raises(RuntimeError):
        R.reread(datetime(2026, 12, 27, tzinfo=UTC), perps=perps())


def test_frozen_dates_match_registration():
    assert [str(d) for d, _ in R.DATES_2027] == ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28",
                                                 "2027-09-15", "2027-10-27", "2027-11-17"]
    assert R.READ_AT > datetime(2027, 11, 18, 19, tzinfo=UTC)


def test_dry_run_never_computes_2027(tmp_path, monkeypatch):
    seen = []
    real = R.z_pre
    monkeypatch.setattr(R, "z_pre", lambda P, sched: seen.extend(d for d, _ in sched) or real(P, sched))
    out = R.reread(datetime(2028, 1, 1, tzinfo=UTC), dry_run=True, perps=perps(k_2027=5.0), events_path=events_file(tmp_path))
    assert out["mode"] == "dry_run"
    assert seen and all(d.year < 2027 for d in seen)
    assert "H-P2RR-1" not in out and "H-P2RR-2" not in out and "z_by_date" not in out
    assert out["past_IS"]["n"] == 6 and out["past_HO"]["n"] == 2 and out["ref"]["n"] == 6
    assert out["schedule_2027_dropped"] == [] and len(out["schedule_2027"]) == 8


def test_z_matches_formula_and_is_point_in_time(tmp_path):
    P = perps()
    D, h = R.DATES_2027[0]
    ts = EV.ms_of(D, h)
    z = R.z_pre(P, [(D, ts)])["BTC"][D]
    b = P["BTC"]
    lp = np.log(b.op)
    i1 = int(np.searchsorted(b.ms, ts))
    i0 = i1 - 24
    s = np.std(np.diff(lp[i0 - 30 * 24: i0 + 1]), ddof=1)
    assert z == pytest.approx((lp[i1] - lp[i0]) / (s * math.sqrt(24)), rel=1e-12)
    # data after the statement hour never enters z_pre
    b2 = R.make_perp(b.ms, np.where(b.ms > ts, b.op * 1.5, b.op))
    assert R.z_pre({"BTC": b2}, [(D, ts)])["BTC"][D] == z
    # truncation at as_of removes later bars
    assert R.truncate(b, datetime(2027, 1, 1, tzinfo=UTC)).ms.max() <= R._ms(datetime(2027, 1, 1, tzinfo=UTC))


def test_read_verdicts(tmp_path):
    ev = events_file(tmp_path)
    up = R.reread(R.READ_AT, perps=perps(k_2027=2.0), events_path=ev)
    assert up["mode"] == "read" and up["H-P2RR-1"]["n"] == 8 and up["dropped"] == []
    assert up["H-P2RR-1"]["verdict"] == "supports"
    assert up["H-P2RR-2"]["d"] > 0
    down = R.reread(R.READ_AT, perps=perps(k_2027=-2.0), events_path=ev)
    assert down["H-P2RR-1"]["verdict"] == "contradicts" and down["H-P2RR-2"]["verdict"] == "supports"


def test_moved_meetings_dropped_and_small_n_inconclusive(tmp_path):
    kept = R.DATES_2027[:4]
    moved = [(date(2027, 7, 29), 18)]                    # a moved meeting is not replaced
    out = R.reread(datetime(2028, 1, 1, tzinfo=UTC), perps=perps(k_2027=3.0), events_path=events_file(tmp_path, (*kept, *moved)))
    assert out["dropped"] == [str(d) for d, _ in R.DATES_2027[4:]]
    assert out["H-P2RR-1"]["n"] == 4 and out["H-P2RR-1"]["verdict"] == "inconclusive"


def test_decay_rule():
    ref = np.array([0.1, -0.2, 0.3, 0.0, -0.1])
    assert R.decay_test(np.array([-0.5, 0.0, 0.2]), ref)["verdict"] == "supports"
    assert R.decay_test(np.array([2.0, 2.2, 1.8, 2.1]), ref)["verdict"] == "contradicts"
    assert R.decay_test(np.array([]), ref)["verdict"] == "inconclusive"
