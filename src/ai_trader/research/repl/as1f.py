"""H-REP-AS1F: forward replication of H-AS1 on the first 20 collected days from 2027-01-01, with H-AS1's frozen function.

Frozen code: untested2.flow3s.as1 (sha256 of its source registered in REPL.yaml; the read refuses on a mismatch), run on a
3 s cache of the 20 Tier-A perps built exactly as UNTESTED-2's extract (Lake.read_asof per UTC day partition, columns COLS,
8 symbols per read) into data/research/repl/as1f/f3/linear/. Module constants are re-pointed only: F3 -> the REPL cache,
START = 2027-01-01, END = the day after the 20th collected day, PART_B = the 11th collected day (descriptive halves).

COLLECTED DAY: a UTC day from 2027-01-01 whose flow_3s linear partition has candles for >= 15 of the 20 Tier-A perps.
The read refuses before the 20th collected day has ended plus 1 day (and before 2027-01-21), refuses unless D-REPL-0's
H-AS1 reproduction passed (RB-1) and the as1 source hash matches. flow_3s must not be pruned before the read (the lake keeps
>= 14 days; days 1-20 must be extracted within 14 days of their date, so `extract` is run at least weekly from 2027-01-08).

Registered statistic: as1()['all']['h30'] (hourly pooled equal-weight mean over perps, NW lag 2, one-sided p_gt).
Reported (no verdict): h60, h300 and the two 10-day halves.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots heavy --threads 1 \
        --name repl_as1f -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.as1f extract|read
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from datetime import UTC, date, datetime, timedelta

import polars as pl

from ai_trader.research.repl import common as C

AS1_SHA256 = "d20f0117f078404553edeb5a43a2eafa2819c2f47fe7d4480fb5b54685b1ebb1"
D0 = datetime(2027, 1, 1, tzinfo=UTC)
N_DAYS = 20
MIN_PERPS = 15
F3 = C.OUT / "as1f" / "f3"
EARLIEST = date(2027, 1, 21)


def check_frozen() -> None:
    from ai_trader.research.untested2 import flow3s as U

    h = hashlib.sha256(inspect.getsource(U.as1).encode("utf-8")).hexdigest()
    if h != AS1_SHA256:
        raise SystemExit(f"H-REP-AS1F: untested2.flow3s.as1 changed (sha256 {h} != registered {AS1_SHA256})")


def lake_days() -> list[datetime]:
    root = C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
    out = []
    for p in sorted(root.glob("date=*")):
        d = datetime.fromisoformat(p.name[5:]).replace(tzinfo=UTC)
        if d >= D0:
            out.append(d)
    return out


def extract(today: datetime | None = None) -> dict:
    """Copy each complete January day of the 20 perps from the lake (read_asof) into the REPL cache; idempotent."""
    from ai_trader.research.untested2 import flow3s as U
    from ai_trader.storage.lake import Lake

    today = today or datetime.now(UTC)
    od = C.guard(F3 / "linear" / "x").parent
    lake, log = Lake(), []
    for day in lake_days():
        if day + timedelta(days=1) > today:
            continue
        p = od / f"{day.date().isoformat()}.parquet"
        if p.exists():
            continue
        part = U.DayPart(lake, day, "linear")
        parts = []
        for i in range(0, len(U.PERPS), 8):
            df = part.read_asof("flow_3s", today, symbols=U.PERPS[i:i + 8], start=day, end=day + timedelta(days=1),
                                filters={"venue": "bybit", "category": "linear"}, columns=U.COLS["linear"])
            if df.height:
                parts.append(df.drop("known_ts"))
        d = pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()
        d.write_parquet(C.guard(p))
        log.append({"day": str(day.date()), "rows": d.height, "perps": int(d["symbol"].n_unique()) if d.height else 0})
    return {"extracted": log}


def collected_days() -> list[date]:
    out = []
    for f in sorted((F3 / "linear").glob("*.parquet")):
        n = pl.scan_parquet(f).select(pl.col("symbol").n_unique()).collect().item()
        if n >= MIN_PERPS:
            out.append(date.fromisoformat(f.stem))
    return out[:N_DAYS]


def read(today: date | None = None) -> dict:
    from ai_trader.research.repl.repro import gate
    from ai_trader.research.untested2 import flow3s as U

    today = today or datetime.now(UTC).date()
    if today < EARLIEST:
        raise SystemExit(f"H-REP-AS1F is read on or after {EARLIEST} and after the 20th collected day; today is {today}")
    gate(("as1",))
    check_frozen()
    days = collected_days()
    if len(days) < N_DAYS or today <= days[-1] + timedelta(days=1):
        raise SystemExit(f"H-REP-AS1F: {len(days)} collected days so far; the read needs {N_DAYS} complete days")
    keep = (U.F3, U.START, U.END, U.PART_B, U.save_json)
    captured: dict = {}
    U.F3 = F3
    U.START = datetime.combine(days[0], datetime.min.time(), UTC)
    U.END = datetime.combine(days[-1] + timedelta(days=1), datetime.min.time(), UTC)
    U.PART_B = datetime.combine(days[10], datetime.min.time(), UTC)
    U.save_json = lambda name, obj: captured.setdefault(name, obj)
    try:
        r = U.as1()
    finally:
        U.F3, U.START, U.END, U.PART_B, U.save_json = keep
    h = r["all"]["h30"]
    v = "supports" if (h["mean"] > 0 and h["p_gt"] < 0.05) else "contradicts" if h["p_lt"] < 0.05 else "inconclusive"
    return {"id": "H-REP-AS1F", "segment": "clean_holdout", "verdict": v, "days": [str(d) for d in days],
            "h30": h, "h60": r["all"]["h60"], "h300": r["all"]["h300"], "halves": {k: r[k]["h30"] for k in ("A", "B")}}


if __name__ == "__main__":
    cmd = sys.argv[1]
    print(json.dumps(C.jsonable(extract() if cmd == "extract" else read()), indent=1, default=str))
