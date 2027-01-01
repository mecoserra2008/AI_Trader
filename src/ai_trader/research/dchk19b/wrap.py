"""The read-only write-time wrapper of D-KNOWNTS-RERUN.

adjust() is pure (unit-tested): given rows of the lake table `alt_series` or `bars` (all columns), the late-key table and a
view, it returns the rows the view makes available at `as_of`:
  B  no adjustment;
  W  late rows' known_ts := their first regular write time w; late rows with w > as_of removed (write-time availability);
  D  late rows removed (absent at use: the information at each late row's own known_ts + 60 min).
An optional as-run cut (`cut_ms`, the original run's time) removes, in every view, rows with known_ts > cut and late rows
written after cut: it reproduces what the original run could read when it ran before its own as_of (disclosed per id).

install() patches storage.Lake.read_asof in THIS process only: the original read runs unchanged with all columns, adjust()
is applied, and the requested columns are returned. Tables other than alt_series / bars pass through untouched.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import polars as pl

from . import common as C

ALT_KEY = ("source", "series_id", "entity")
BAR_KEY = ("venue", "price_type", "freq", "symbol")
KEYS = {"alt_series": ALT_KEY, "bars": BAR_KEY}

STATE: dict = {"mode": "B", "cut_ms": None, "late": {}, "counts": defaultdict(lambda: defaultdict(int))}


def _ms(t) -> int:
    if isinstance(t, datetime):
        return int(t.timestamp() * 1000)
    return int(t)


def adjust(df: pl.DataFrame, table: str, as_of, mode: str, late: pl.DataFrame | None, cut_ms: int | None = None,
           counts: dict | None = None) -> pl.DataFrame:
    if table not in KEYS or df.height == 0 or "event_ts" not in df.columns:
        return df
    if mode not in C.MODES:
        raise ValueError(mode)
    key = KEYS[table]
    miss = [k for k in key if k not in df.columns]
    if miss:
        raise KeyError(f"adjust needs the full key, missing {miss}")
    a_ms = _ms(as_of)
    cols = df.columns
    kt_dtype = df.schema["known_ts"]
    x = df.with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("_e"),
                        pl.col("known_ts").cast(pl.Datetime("ms", "UTC")).cast(pl.Int64).alias("_k"))
    if late is not None and late.height:
        lk = late.select(*[pl.col(k).cast(pl.Utf8) for k in key], pl.col("e").cast(pl.Int64).alias("_e"), pl.col("w").cast(pl.Int64).alias("_w"))
        x = x.with_columns(*[pl.col(k).cast(pl.Utf8).alias(f"_s_{k}") for k in key])
        lk = lk.rename({k: f"_s_{k}" for k in key})
        x = x.join(lk, on=[*(f"_s_{k}" for k in key), "_e"], how="left").drop([f"_s_{k}" for k in key])
    else:
        x = x.with_columns(pl.lit(None, dtype=pl.Int64).alias("_w"))
    n0 = x.height
    is_late = pl.col("_w").is_not_null()
    if cut_ms is not None:
        x = x.filter((pl.col("_k") <= cut_ms) & (~is_late | (pl.col("_w") <= cut_ms)))
    n_cut = n0 - x.height
    n_late = int(x.select(is_late.sum()).item())
    if mode == "W":
        x = x.filter(~is_late | (pl.col("_w") <= a_ms))
        newk = pl.when(is_late & (pl.col("_w") > pl.col("_k"))).then(pl.col("_w")).otherwise(pl.col("_k"))
        x = x.with_columns(newk.cast(pl.Datetime("ms", "UTC")).cast(kt_dtype).alias("known_ts"))
    elif mode == "D":
        x = x.filter(~is_late)
    if counts is not None:
        counts["rows_in"] += n0
        counts["removed_by_cut"] += n_cut
        counts["late_rows_seen"] += n_late
        counts["rows_out"] += x.height
    return x.select(cols)


def load_late() -> dict[str, pl.DataFrame]:
    return {"alt_series": pl.read_parquet(C.OUT / "late_alt.parquet"), "bars": pl.read_parquet(C.OUT / "late_bars.parquet")}


_ORIG = None


def install() -> None:
    """Patch Lake.read_asof in this process (idempotent)."""
    global _ORIG
    from ai_trader.storage.lake import Lake

    if _ORIG is not None:
        return
    _ORIG = Lake.read_asof
    STATE["late"] = load_late()

    def read_asof(self, table, as_of, *, symbols=None, start=None, end=None, filters=None, columns=None):
        if table not in KEYS:
            return _ORIG(self, table, as_of, symbols=symbols, start=start, end=end, filters=filters, columns=columns)
        df = _ORIG(self, table, as_of, symbols=symbols, start=start, end=end, filters=filters, columns=None)
        mode = effective(STATE["mode"], table)
        STATE["counts"][f"{STATE['mode']}:{table}"]["calls"] += 1
        df = adjust(df, table, as_of, mode, STATE["late"].get(table), STATE["cut_ms"], STATE["counts"][f"{STATE['mode']}:{table}"])
        return df.select(list(columns)) if columns else df

    Lake.read_asof = read_asof


def effective(mode: str, table: str) -> str:
    """'Da' (arm): D on alt_series, B on bars (used where the frozen code refuses bars with late hours removed)."""
    if mode == "Da":
        return "D" if table == "alt_series" else "B"
    return mode


def set_mode(mode: str, cut_ms: int | None = None) -> None:
    if mode not in (*C.MODES, "Da"):
        raise ValueError(mode)
    STATE["mode"] = mode
    STATE["cut_ms"] = cut_ms


def counts() -> dict:
    return {k: dict(v) for k, v in STATE["counts"].items()}
