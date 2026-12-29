"""Exchange announcement feed: Bybit / OKX / KuCoin listing, delisting and maintenance notices (DATAOPS 2026-12-29).

The WMN scrape (ai_trader.research.wmn_data, data/research/wmn/events.parquet) stopped on 2026-11-27 (file written
2026-11-27 22:40:19 UTC). This module refreshes the three announcement sources with the same public endpoints, parsers and
event builder (wmn_data.fetch_* / build_events), without touching events.parquet, which registered studies read:

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.annfeed refresh

  -> data/research/wmn/feed/raw/ann_<YYYYMMDDTHHMMZ>.json.gz     every raw API item of this fetch (vintage, kept)
     data/research/wmn/feed/instruments_<YYYYMMDD>.parquet       the instrument list used for symbol tagging
     data/research/wmn/feed/ann_<YYYYMMDDTHHMMZ>.parquet          this fetch, built as WMN events (today's vintage)
     data/research/wmn/events_refresh.parquet                    append-only feed: every row of events.parquet unchanged,
                                                                 plus announcement rows with known_ts > the cutoff
                                                                 (the previous feed's fetch time; first run: the WMN build)
     data/research/wmn/feed/late_seen.parquet                    rows published before the cutoff that the earlier
                                                                 fetches did not have (kept apart: not point in time)
     data/research/wmn/feed/log.jsonl                            one line per fetch (counts, cutoff, sizes)

Point in time: known_ts = the exchange publish time (as WMN). A row enters events_refresh only if it was published after
the previous fetch, so history before any fetch is never rewritten; first_seen_ms of every appended row is in log.jsonl's
fetch time. Public endpoints only, no keys; the per-host spacing of wmn_data.get (0.25-0.5 s) is kept. Idempotent: run it
daily. Nothing here writes data/lake or events.parquet.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import UTC, datetime, timedelta

import polars as pl

from ai_trader.research import wmn_data as wd

FEED = wd.OUT / "feed"
OLD = wd.OUT / "events.parquet"
MERGED = wd.OUT / "events_refresh.parquet"
LOG = FEED / "log.jsonl"
SOURCES = ("bybit_ann", "okx_ann", "kucoin_ann")
WMN_BUILT_MS = 1795819219583          # events.parquet mtime 2026-11-27 22:40:19.58 UTC
OVERLAP = timedelta(days=10)          # re-fetch window before the cutoff (late edits, slow pages)


def _cutoff() -> int:
    if LOG.exists():
        lines = [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines() if x.strip()]
        ok = [x for x in lines if x.get("status") == "ok"]
        if ok:
            return int(ok[-1]["fetched_ms"])
    return WMN_BUILT_MS


def fetch_bybit_since(since_ms: int, log=print) -> list[dict]:
    """Bybit announcements, newest first, until a whole page is older than since_ms."""
    out, page = [], 1
    while True:
        d = wd.get("https://api.bybit.com/v5/announcements/index", {"locale": "en-US", "limit": 100, "page": page})
        if not d or d.get("retCode") != 0:
            raise RuntimeError(f"bybit announcements page {page} failed")
        lst = d["result"]["list"]
        if not lst:
            break
        out.extend(lst)
        newest = max(int(x.get("publishTime") or x.get("dateTimestamp") or 0) for x in lst)
        if newest < since_ms:
            break
        page += 1
    log(f"  bybit: {len(out)} items, {page} pages")
    return out


def fetch_okx_since(since_ms: int, log=print) -> list[dict]:
    out = []
    for t in wd.OKX_TYPES:
        page = 1
        while True:
            d = wd.get("https://www.okx.com/api/v5/support/announcements", {"annType": t, "page": page}, host_gap=0.5)
            if not d or d.get("code") != "0":
                raise RuntimeError(f"okx {t} page {page} failed")
            det = (d.get("data") or [{}])[0].get("details") or []
            if not det:
                break
            out.extend(det)
            if max(int(x.get("pTime") or 0) for x in det) < since_ms or page >= int(d["data"][0].get("totalPage") or 0):
                break
            page += 1
        log(f"  okx {t}: {page} pages, total {len(out)}")
    return out


def refresh(now: datetime | None = None, log=print) -> dict:
    now = now or datetime.now(UTC)
    now_ms = wd.ms(now)
    stamp = now.strftime("%Y%m%dT%H%MZ")
    FEED.mkdir(parents=True, exist_ok=True)
    (FEED / "raw").mkdir(exist_ok=True)
    cut = _cutoff()
    since = cut - int(OVERLAP.total_seconds() * 1000)
    log(f"cutoff {datetime.fromtimestamp(cut / 1000, UTC).isoformat()} (fetch from {datetime.fromtimestamp(since / 1000, UTC).date()})")

    inst_p = FEED / f"instruments_{now:%Y%m%d}.parquet"
    if inst_p.exists():
        inst = pl.read_parquet(inst_p)
    else:
        inst = wd.fetch_instruments()
        inst.write_parquet(inst_p)
    by = fetch_bybit_since(since, log)
    ok = fetch_okx_since(since, log)
    ku = wd.fetch_kucoin_ann(start=datetime.fromtimestamp(since / 1000, UTC), log=log)
    raw_p = FEED / "raw" / f"ann_{stamp}.json.gz"
    with gzip.open(raw_p, "wt", encoding="utf-8") as f:
        json.dump({"fetched_ms": now_ms, "bybit": by, "okx": ok, "kucoin": ku}, f)

    fresh = wd.build_events(by, ok, ku, [], {}, [], {}, inst, None)
    fresh.write_parquet(FEED / f"ann_{stamp}.parquet", compression="zstd")

    base = pl.read_parquet(MERGED if MERGED.exists() else OLD)
    have = set(base["event_id"].to_list())
    new = fresh.filter((pl.col("known_ts") > cut) & ~pl.col("event_id").is_in(list(have)))
    late = fresh.filter((pl.col("known_ts") <= cut) & ~pl.col("event_id").is_in(list(have)))
    merged = pl.concat([base, new.select(base.columns)], how="vertical").sort("known_ts", maintain_order=True)
    tmp = MERGED.with_suffix(".parquet.tmp")
    merged.write_parquet(tmp, compression="zstd")
    tmp.replace(MERGED)
    if late.height:
        lp = FEED / "late_seen.parquet"
        late = late.with_columns(pl.lit(now_ms).alias("first_seen_ms"))
        if lp.exists():
            prev = pl.read_parquet(lp)
            late = pl.concat([prev, late.filter(~pl.col("event_id").is_in(prev["event_id"].to_list()))], how="vertical")
        late.write_parquet(lp, compression="zstd")

    per = {s: int(new.filter(pl.col("source") == s).height) for s in SOURCES}
    delist = int(new.filter(pl.col("category").str.contains("delist")).height)
    last = {s: (fresh.filter(pl.col("source") == s)["known_dt"].max() or None) for s in SOURCES}
    rec = {"status": "ok", "fetched_ms": now_ms, "fetched": now.isoformat(timespec="seconds"), "cutoff_ms": cut,
           "raw_items": {"bybit": len(by), "okx": len(ok), "kucoin": len(ku)}, "appended": per, "appended_delist": delist,
           "late_seen": int(late.height), "rows_total": merged.height,
           "last_known": {k: (v.isoformat() if v else None) for k, v in last.items()},
           "bytes": {"merged": MERGED.stat().st_size, "raw": raw_p.stat().st_size}}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="annfeed")
    ap.add_argument("cmd", choices=["refresh"])
    ap.parse_args(argv)
    print(json.dumps(refresh(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
