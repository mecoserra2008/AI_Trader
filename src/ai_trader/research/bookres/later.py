"""BOOKRES IP-1 later reads MEC-LIQ-BOOKRES-L and MEC-LIQ-PERMIMP-L (2027 H1; passive: flow_1m and liquidations accrue from
the collectors and daily_ops' rollup). Same frozen design (common.FROZEN) and the same four null families as run.py on the
LATER window: events 2027-01-02 .. 2027-06-30 (flow grid from 2026-12-25 so the trailing 7-day threshold has history),
parts Q1 (01-02 .. 03-31) and Q2 (04-01 .. 06-30). Refuses before 2027-07-15. Data-failed (inconclusive) if flow_1m has no
partition for 2027-06-29 or 2027-06-30, or fewer than 100 matched events for the id's metric.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name bookres_later -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookres.later
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import UTC, date, datetime

from ai_trader.research.bookres import common as C
from ai_trader.research.bookres import run as R

READ_DATE = date(2027, 7, 15)


def read(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now.date() < READ_DATE:
        raise RuntimeError(f"BOOKRES later reads refuse before {READ_DATE}")
    win = replace(C.LATER, as_of=now)
    o = {"window": str(win), "cfg": asdict(C.FROZEN), "read_at": now.isoformat()}
    if not (C.day_files(date(2027, 6, 29)) and C.day_files(date(2027, 6, 30))):
        o["data_failed"] = "flow_1m partitions for 2027-06-29 / 06-30 missing"
        o["MEC-LIQ-BOOKRES-L"] = o["MEC-LIQ-PERMIMP-L"] = {"verdict": "inconclusive"}
        return o
    res = C.process(win, C.FROZEN, names=("R10", "P"), W=R.W, batch=5, log=R.log)
    ev = res["events"]
    ev.write_parquet(C.out("later_events.parquet"))
    e = R.evaluate(win, C.FROZEN, res)
    for hid, lid in (("MEC-LIQ-BOOKRES", "MEC-LIQ-BOOKRES-L"), ("MEC-LIQ-PERMIMP", "MEC-LIQ-PERMIMP-L")):
        r = dict(e[hid])
        if r["stat"]["pooled"]["n"] < 100:
            r["data_failed"] = f"matched events {r['stat']['pooled']['n']} < 100"
            r["verdict"] = "inconclusive"
        o[lid] = r
    o["arms"] = e["arms"]
    C.save("later.json", o)
    return o


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read()), indent=1)[:6000])
