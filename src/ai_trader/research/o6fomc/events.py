"""O6FOMC event dates and matched no-event days (block O6FOMC COMMON DEFINITIONS).

Event dates = the pre-published FOMC schedule (desk decision 2026-12-27) read from the existing
data/research/news/events/events.parquet (kind 'fomc'; ai_trader.news.events, federalreserve.gov). research.fomcbase's 2026
presser dates must be a subset (checked). Unscheduled meetings are never events and are excluded from matched days.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[4]
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
OUT = ROOT / "data" / "research" / "o6fomc"
CUT = date(2026, 7, 1)
H_MS, DAY_MS = 3_600_000, 86_400_000
MATCH_WEEKS = (-4, -3, -2, -1, 1, 2, 3, 4)
PIT_WEEKS = (-8, -7, -6, -5, -4, -3, -2, -1)
EXCL_DAYS = 3


def seg(d: date) -> str:
    return "IS" if d < CUT else "HO"


def ms_of(d: date, h: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000) + h * H_MS


def schedule(path: Path = EVENTS) -> tuple[list[tuple[date, int]], list[date]]:
    """([(statement date D, statement ms)] for scheduled meetings, [all statement dates incl. unscheduled])."""
    e = pl.read_parquet(path).filter(pl.col("kind").is_in(["fomc", "fomc_unscheduled"])).sort("scheduled_ts")
    sched, every = [], []
    for k, ts in zip(e["kind"].to_list(), e["scheduled_ts"].to_list(), strict=True):
        d = ts.astimezone(UTC).date()
        every.append(d)
        if k == "fomc":
            sched.append((d, int(ts.timestamp() * 1000)))
    return sched, every


def fomcbase_dates() -> list[date]:
    from ai_trader.research.fomcbase.build import PRESSERS

    return [date.fromisoformat(p[0]) for p in PRESSERS]


def check_fomcbase(sched: list[tuple[date, int]]) -> dict:
    s = {d for d, _ in sched}
    fb = fomcbase_dates()
    return {"fomcbase": [str(d) for d in fb], "all_in_schedule": all(d in s for d in fb),
            "schedule_2026": sorted(str(d) for d in s if d.year == 2026)}


def matched_days(D: date, every: list[date], weeks: tuple[int, ...] = MATCH_WEEKS, excl: int = EXCL_DAYS) -> list[date]:
    """Same weekday as D in the given week offsets, excluding days within `excl` calendar days of any FOMC statement."""
    out = []
    for k in weeks:
        m = D + timedelta(days=7 * k)
        if all(abs((m - x).days) > excl for x in every):
            out.append(m)
    return out
