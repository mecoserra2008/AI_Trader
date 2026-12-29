"""FWDREP daily extractor (the loop the desk adds; this block adds none): copies each complete January 2027 UTC day of
lake flow_3s for H-FWDREP-TFPEG (LINEAR, the 35 TradFi perps) and H-FWDREP-CSPOT (SPOT, the 20 pairs) into COSTAUD's
compact 3 s format (costaud.build.compact) before the lake's 14-day flow_3s floor can prune it.

    PYTHONIOENCODING=utf-8 timeout 3600 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots heavy --threads 1 \
        --name fwdrep_x -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fwdrep.extract

- For each UTC day D in [2027-01-01, 2027-01-31] that is complete (now >= D + 1 day + 2 h) and has no file yet: one
  point-in-time read (Lake.read_asof at now) of the day's flow_3s partition for the listed symbols, 8 symbols per read,
  written to data/research/fwdrep/{tf3,s3}/<D>.parquet through a .part file and an atomic rename.
- Idempotent: a day already on disk is never rewritten. A day the lake no longer holds is logged as missing.
- No-op before 2027-01-01 02:00 UTC; nothing to do once all 31 days of both caches exist; stops trying after 2027-02-15.
- Read-only on the lake (the write guard refuses data/lake). About 10-40 MB a day per cache; peak well under 900 MB.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

from ai_trader.research.fwdrep import common as C

BATCH = 8
DUCK_MB = "192MB"
JOBS = (("linear", C.TF_SYMBOLS, "tf3"), ("spot", C.SPOT_PAIRS, "s3"))


def _dirs():
    return {"tf3": C.TF3, "s3": C.S3}


def build_day(lake, day: date, category: str, symbols, out_dir, as_of: datetime) -> dict:
    """One UTC day of one flow_3s category for the listed symbols, point in time at as_of."""
    import pyarrow.parquet as pq

    from ai_trader.research.costaud.build import COLS, compact
    from ai_trader.research.costrep.build import DayDir

    out = out_dir / f"{day.isoformat()}.parquet"
    tag = {"day": day.isoformat(), "category": category}
    if out.is_file():
        return {**tag, "skipped": True}
    d0 = datetime(day.year, day.month, day.day, tzinfo=UTC)
    part = DayDir(lake, "flow_3s", d0, category)
    if not part.exists():
        return {**tag, "missing": True}
    have = set(part.symbols(as_of))
    syms = [s for s in symbols if s in have]
    tmp = C.guard(out.with_suffix(".parquet.part"))
    w, rows, kmax = None, 0, None
    for i in range(0, len(syms), BATCH):
        df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + BATCH], start=d0, end=d0 + timedelta(days=1),
                            filters={"venue": "bybit", "category": category}, columns=COLS)
        if df.height == 0:
            continue
        k = df["known_ts"].max()
        kmax = k if kmax is None or k > kmax else kmax
        c = compact(df)
        rows += c.height
        t = c.to_arrow()
        if w is None:
            w = pq.ParquetWriter(str(tmp), t.schema, compression="zstd")
        w.write_table(t, row_group_size=28_800)
        del df, c, t
    if w is not None:
        w.close()
    if kmax is not None and kmax > as_of:
        raise RuntimeError("look-ahead: known_ts > as_of")
    if rows:
        tmp.replace(out)
    return {**tag, "symbols": len(syms), "absent": sorted(set(symbols) - have), "rows": rows, "kmax": str(kmax) if kmax is not None else None}


def due_days(now: datetime) -> list[date]:
    out, d = [], C.EXTRACT_FIRST
    while d <= C.EXTRACT_LAST and datetime(d.year, d.month, d.day, tzinfo=UTC) + timedelta(days=1) + C.READY_LAG <= now:
        out.append(d)
        d += timedelta(days=1)
    return out


def extract(now: datetime | None = None, lake=None) -> dict:
    now = now or datetime.now(UTC)
    if now < C.JAN1 + C.READY_LAG:
        return {"noop": "before 2027-01-01 02:00 UTC", "now": now.isoformat()}
    if now.date() > C.EXTRACT_BACKSTOP:
        return {"noop": f"after the backstop {C.EXTRACT_BACKSTOP}", "now": now.isoformat()}
    dirs = _dirs()
    log = []
    for d in due_days(now):
        for cat, syms, key in JOBS:
            if (dirs[key] / f"{d.isoformat()}.parquet").is_file():
                continue
            if lake is None:
                from ai_trader.research.forward_tests import _flow_lake

                lake = _flow_lake(None, DUCK_MB)
                lake.con.execute("SET threads = 1")
            r = build_day(lake, d, cat, syms, dirs[key], now)
            log.append(r)
            print(json.dumps(r), flush=True)
            with C.guard(C.OUT / "extract_log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({**r, "run": now.isoformat()}) + "\n")
    have = {k: len(list(v.glob("2027-01-*.parquet"))) for k, v in dirs.items()}
    return {"extracted": log, "days_on_disk": have}


if __name__ == "__main__":
    print(json.dumps(extract()))
