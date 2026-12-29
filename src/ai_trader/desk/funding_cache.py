"""Per-symbol cache of Bybit REST funding settlements, so the desk's funding percentile really covers 90 days (READAUD D-XS-1).

Bug fixed (READAUD 2026-12-29, D-XS-1 bug 1): perps without a fresh lake print got one REST page of 200 settlements, so
the "90 d" percentile ran on a median 22 / 33 / 66 days at 1 / 4 / 8 h intervals. Now every REST symbol is paged back to
WINDOW (Bybit v5 funding/history, endTime paging, <= MAX_PAGES pages: 91 days at 1 h is 2,184 prints, 11 pages), and the
result is cached here so later snapshots fetch only the newest page (one call per symbol, as before) and page further
only until they overlap the cached prints.

    data/desk/funding_rest_cache.parquet   symbol, event_ts, rate, known_ts (known_ts = receive time of the page that
                                           first returned the print, so cached rows stay point in time)
    data/desk/funding_rest_cache.json      {symbol: {"floor": iso | "listing" | null, "updated": iso}}

`floor` is how far back the cached prints are known to be complete: the start of the window that a fetch reached, or
"listing" when Bybit returned the first print of the contract. null = an incomplete fetch (page cap or a failed page):
the next run pages back to the full window again. The cache is not the lake; it is trimmed to KEEP days and written
atomically (core.atomic), so a concurrent run sees the old file or the new one.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from ai_trader.core.atomic import atomic_write_parquet, atomic_write_text

WINDOW = timedelta(days=91)          # same read window as snapshot.lake_funding (funding_stats then cuts 90 days)
KEEP = timedelta(days=93)
MAX_PAGES = 12
CACHE_FILE = Path("data") / "desk" / "funding_rest_cache.parquet"
META_FILE = Path("data") / "desk" / "funding_rest_cache.json"
SCHEMA = {"event_ts": pl.Datetime("us", "UTC"), "rate": pl.Float64, "known_ts": pl.Datetime("us", "UTC")}


def load(root: Path) -> tuple[dict[str, pl.DataFrame], dict[str, dict]]:
    """Cached frames by symbol and the meta block; empty on a missing or unreadable cache (the run then pages in full)."""
    frames: dict[str, pl.DataFrame] = {}
    meta: dict[str, dict] = {}
    try:
        p = root / CACHE_FILE
        if p.is_file():
            d = pl.read_parquet(p)
            frames = {s: g.drop("symbol").select(list(SCHEMA)).cast(SCHEMA).sort("event_ts") for (s,), g in d.group_by(["symbol"])}
        m = root / META_FILE
        if m.is_file():
            meta = json.loads(m.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a bad cache only costs a full re-page
        return {}, {}
    return frames, meta


def _complete_to(meta: dict | None, start: datetime) -> bool:
    fl = (meta or {}).get("floor")
    if fl == "listing":
        return True
    if not fl:
        return False
    return datetime.fromisoformat(fl) <= start


def fetch_one(by, symbol: str, now: datetime, cached: pl.DataFrame | None, meta: dict | None, max_pages: int = MAX_PAGES) -> tuple[pl.DataFrame, dict]:
    """Merged history for one symbol (event_ts >= now - WINDOW) and its new meta. Pages only back to the newest cached
    print when the cache is complete for this window; otherwise back to the window start."""
    start = now - WINDOW
    have = cached is not None and cached.height > 0
    stop_at = cached["event_ts"].max() if have and _complete_to(meta, start) else None
    new, info = by.funding_history_paged(symbol, start, stop_at=stop_at, max_pages=max_pages)
    reached = info["reached"]
    if reached == "stop_at":
        merged = pl.concat([cached.select(list(SCHEMA)), new.select(list(SCHEMA))])
        floor = (meta or {}).get("floor")
    else:
        # no overlap with a complete cache: the fetched pages stand alone (merging older cached prints could hide a gap
        # inside the window); floor null = incomplete, so the next run pages back to the window start again
        merged = new.select(list(SCHEMA))
        floor = start.isoformat() if reached == "start" else ("listing" if reached == "listing" else None)
    merged = merged.sort("known_ts").unique("event_ts", keep="first").filter(pl.col("event_ts") >= start).sort("event_ts")
    return merged, {"floor": floor, "updated": now.isoformat(), "pages": info["pages"], "reached": reached}


def save(root: Path, frames: dict[str, pl.DataFrame], meta: dict[str, dict], now: datetime) -> None:
    keep_from = now - KEEP
    parts = [f.filter(pl.col("event_ts") >= keep_from).select(list(SCHEMA)).with_columns(pl.lit(s).alias("symbol"))
             for s, f in frames.items() if f is not None and f.height]
    d = pl.concat(parts).select(["symbol", *SCHEMA]) if parts else pl.DataFrame(schema={"symbol": pl.Utf8, **SCHEMA})
    live = set(d["symbol"].unique().to_list()) if d.height else set()
    meta = {s: {k: v for k, v in m.items() if k in ("floor", "updated")} for s, m in meta.items() if s in live}
    atomic_write_parquet(d, root / CACHE_FILE)
    atomic_write_text(root / META_FILE, json.dumps(meta, indent=0, sort_keys=True))


def funding_rest(by, root: Path, symbols: list[str], now: datetime | None = None, *, pmap=None, errors: list | None = None,
                 write: bool = True) -> tuple[dict[str, pl.DataFrame], dict[str, dict]]:
    """Funding history (>= now - WINDOW) for `symbols` from the cache plus REST pages. A symbol whose fetch fails keeps its
    cached rows (they are point in time, just older) and the error is appended to `errors`."""
    now = now or datetime.now(UTC)
    frames, meta = load(root)
    run = pmap or (lambda fn, xs: [_safe(fn, x) for x in xs])
    res = run(lambda s: fetch_one(by, s, now, frames.get(s), meta.get(s)), symbols)
    out, info = {}, {}
    for s, r in zip(symbols, res, strict=True):
        if isinstance(r, Exception):
            if errors is not None:
                errors.append(f"funding {s}: {type(r).__name__}: {str(r)[:100]}")
            if s in frames and frames[s].height:
                out[s] = frames[s].filter(pl.col("event_ts") >= now - WINDOW)
            continue
        out[s], m = r
        frames[s] = out[s]
        meta[s] = {"floor": m["floor"], "updated": m["updated"]}
        info[s] = m
    if write:
        try:
            save(root, frames, meta, now)
        except Exception as e:  # noqa: BLE001 - the snapshot never fails on its cache
            if errors is not None:
                errors.append(f"funding cache write: {type(e).__name__}: {str(e)[:100]}")
    return out, info


def _safe(fn, x):
    try:
        return fn(x)
    except Exception as e:  # noqa: BLE001
        return e


__all__ = ["CACHE_FILE", "MAX_PAGES", "META_FILE", "WINDOW", "fetch_one", "funding_rest", "load", "save"]
