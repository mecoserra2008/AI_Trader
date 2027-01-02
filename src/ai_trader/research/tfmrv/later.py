"""OSA-TFM-YOUNG-L (IP-1 later read): the same comparison on 2027 H1 origins (frozen at the premise commit).

Refuses before 2027-07-12 00:00 UTC. DATA-FAILED (no verdict) unless data/research/casclong/by1h has been refreshed through
2027-06-30 23:00 UTC for at least 10 young coins (the refresh is a download and the user's decision; nothing is downloaded
here). The read rebuilds the panel with data.build_panel on the refreshed files, restricts origins to 2027-01-04 .. 2027-06-30,
fits the panel HAR weekly and the 5-seed transformer at each month start (2027-01 .. 06; training on every window whose target
day ends at or before the month start, all history since 2024-12-01) exactly as run.build_forecasts, and applies
stats.compare with fixed lines recomputed on the 2027 design by the premise's E1 procedure (200 pool-split equal-accuracy
worlds; q95 / q05): supports iff t > max(flip q95, E1 q95); contradicts iff t < min(flip q05, E1 q05).
"""

from __future__ import annotations

from datetime import UTC, datetime

from ai_trader.research.tfmrv import common as C

READ_AFTER = datetime(2027, 7, 12, tzinfo=UTC)
WINDOW = (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 7, 1, tzinfo=UTC))


def ready(now: datetime | None = None) -> tuple[bool, str]:
    import polars as pl

    from ai_trader.research.vovrep import common as VC

    now = now or datetime.now(UTC)
    if now < READ_AFTER:
        return False, f"refuses before {READ_AFTER.isoformat()}"
    n = 0
    for p in VC.BY1H.glob("*.parquet"):
        t = pl.read_parquet(p, columns=["ts"])["ts"].max()
        if t is not None and int(t) >= C.ms(datetime(2027, 6, 30, 23, tzinfo=UTC)):
            n += 1
    if n < 10:
        return False, f"data-failed: only {n} by1h files reach 2027-06-30 23:00 UTC (a by1h refresh is the user's decision)"
    return True, "ok"
