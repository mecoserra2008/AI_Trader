"""Read-through window cache of Lake.read_asof for one hourly SRZ pass (SRZ-PERF, 2026-12-27).

The SRZ resolve step re-read the lake once or twice per non-final row (1h bars, then flow_1m and its 1m-bar fallback), about
1,300 rows an hour at ~0.6 s per DuckDB scan of the whole parquet glob: 35-75 min per pass. Within one pass every read has
the same as_of and lies inside [oldest pending origin, as_of), so one wide read per (table, filters, columns) for all pending
symbols, sliced in memory, returns the same rows:

  - Lake.read_asof keeps, per primary key, the row with the greatest known_ts (ties: filename) among rows with
    known_ts <= as_of that pass the WHERE filters. The filters here (symbol, event_ts window, venue / category / price_type /
    freq) are all primary-key columns of `bars` and `flow_1m`, so they select whole key partitions and the surviving row of a
    key does not depend on how wide the window is.
  - The output is ORDER BY primary key; with the key columns other than symbol / event_ts fixed by the filters, one symbol's
    slice of the wide read is in event_ts order, as the narrow read is (polars filters keep order).
  - The slice uses the narrow read's bounds (event_ts >= start, event_ts < end) on the same millisecond column.

Anything outside that envelope (another as_of, a window outside the prefetched one, several symbols, no column list,
known_ts requested, sub-millisecond bounds, a failed wide read) is passed to the real lake unchanged. A symbol with no rows in
the wide read gets the wide read's empty frame (same columns and dtypes: both reads bind the same parquet glob).
tests/test_srz_forward.py checks old vs new runner output byte for byte on a synthetic lake with revisions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl

from ai_trader.core.time import utc


class WindowCache:
    def __init__(self, lake, as_of: datetime, start: datetime, end: datetime, symbols):
        self.lake = lake
        self.as_of = utc(as_of)
        self.start = utc(start)
        self.end = utc(end)
        self.symbols = sorted(set(symbols))
        self._sym = set(self.symbols)
        self._parts: dict[tuple, tuple[dict[str, pl.DataFrame], pl.DataFrame] | None] = {}
        self.stats = {"served": 0, "delegated": 0, "fills": 0, "fill_failed": 0}

    def __getattr__(self, name: str) -> Any:          # con, spec, ... of the real lake
        return getattr(self.lake, name)

    def _servable(self, as_of, symbols, start, end, columns) -> bool:
        if columns is None or "known_ts" in columns or "symbol" in columns or len(set(columns)) != len(columns):
            return False
        if start is None or end is None or symbols is None or len(symbols) != 1 or symbols[0] not in self._sym:
            return False
        try:
            a, s, e = utc(as_of), utc(start), utc(end)
        except (TypeError, ValueError):
            return False
        if a != self.as_of or s < self.start or e > self.end:
            return False
        return s.microsecond % 1000 == 0 and e.microsecond % 1000 == 0

    def _fill(self, table: str, filters: dict | None, columns) -> tuple[dict[str, pl.DataFrame], pl.DataFrame] | None:
        key = (table, tuple(sorted((k, str(v)) for k, v in (filters or {}).items())), tuple(columns))
        if key in self._parts:
            return self._parts[key]
        cols = ["symbol"] + (["event_ts"] if "event_ts" not in columns else []) + list(columns)
        try:
            wide = self.lake.read_asof(table, self.as_of, symbols=self.symbols, start=self.start, end=self.end, filters=filters,
                                       columns=cols)
        except Exception:  # noqa: BLE001 - the per-call read then behaves exactly as before (same error, same handling)
            self.stats["fill_failed"] += 1
            self._parts[key] = None
            return None
        self.stats["fills"] += 1
        if not wide.height:                               # e.g. no 1m bars in the window: every slice is this empty frame
            self._parts[key] = ({}, wide.head(0))
            return self._parts[key]
        parts = {(k[0] if isinstance(k, tuple) else k): v for k, v in wide.partition_by("symbol", as_dict=True, maintain_order=True).items()}
        self._parts[key] = (parts, wide.head(0))
        return self._parts[key]

    def read_asof(self, table: str, as_of: datetime, *, symbols=None, start=None, end=None, filters=None, columns=None) -> pl.DataFrame:
        if self._servable(as_of, symbols, start, end, columns):
            got = self._fill(table, filters, columns)
            if got is not None:
                parts, empty = got
                df = parts.get(symbols[0])
                self.stats["served"] += 1
                if df is None:                            # same columns and dtypes as the real reader's empty result
                    return empty.select(list(columns))
                return df.filter((pl.col("event_ts") >= utc(start)) & (pl.col("event_ts") < utc(end))).select(list(columns))
        self.stats["delegated"] += 1
        return self.lake.read_asof(table, as_of, symbols=symbols, start=start, end=end, filters=filters, columns=columns)


__all__ = ["WindowCache"]
