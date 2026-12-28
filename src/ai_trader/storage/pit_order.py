"""Deterministic per-key revision order for point-in-time reads (LAKE-TIEBREAK, 2026-12-28; LAKEDUP fix A).

Every reader that keeps "the latest revision per primary key" orders the rows of one key by

  1. known_ts DESC                               the PIT rule, unchanged: the latest revision known at as_of
  2. table completeness DESC NULLS LAST          TIEBREAK below: among copies known at the same instant, the one that
                                                 saw more (more trades, more volume, more book updates, ...)
  3. every stored value column DESC NULLS LAST   schema order: a total order on the row content

and keeps the first row. The candidate set is unchanged (rows with known_ts <= as_of), so no row becomes visible
earlier than before; only the choice among rows known at the same instant changes, and every one of them was knowable
then. File names are not part of the order: compaction rewrites them (it is what turned the 12-09..18 flow_3s ties from
deterministic into arbitrary), and Rust and Python list files differently. Rows equal on every key are identical in
every stored column, so the output does not depend on file order, row order, compaction or the DuckDB thread count.

Floats: NaN sorts above every number (DuckDB and Polars agree), NULL last. The Rust reader
(crates/atx/src/lake_read.rs, `pit_cmp`) implements the same order for the tables it reads (bars, instruments).

This module is the single definition. Lake.read_asof, storage.flow.rollup_day, tools.market_state.FlowLake,
desk.snapshot.read_recent, desk.challenge and research.lakedup.compare import it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import duckdb
import polars as pl

# Bumped when the per-key order changes (it changes past reads on tied keys; log it with any result that depends on it).
READER_VERSION = "asof-v2 (LAKE-TIEBREAK 2026-12-28: known_ts, completeness, content; no file names)"


class _Key:
    """One completeness key: a SQL expression, the same expression in Polars, and the columns it needs."""

    def __init__(self, name: str, sql: str, pl_expr: pl.Expr, cols: Sequence[str]):
        self.name, self.sql, self.pl_expr, self.cols = name, sql, pl_expr, tuple(cols)


def _col(c: str) -> _Key:
    return _Key(c, f'"{c}"', pl.col(c), [c])


def _sum_int(name: str, a: str, b: str) -> _Key:
    return _Key(name, f'(CAST("{a}" AS BIGINT) + CAST("{b}" AS BIGINT))', pl.col(a).cast(pl.Int64) + pl.col(b).cast(pl.Int64), [a, b])


def _sum_f64(name: str, a: str, b: str) -> _Key:
    return _Key(name, f'(CAST("{a}" AS DOUBLE) + CAST("{b}" AS DOUBLE))', pl.col(a).cast(pl.Float64) + pl.col(b).cast(pl.Float64), [a, b])


_FLOW = [_sum_int("n_trades", "n_buy", "n_sell"), _sum_f64("volume", "buy_vol", "sell_vol"), _col("book_updates"), _col("book_cov")]

# completeness keys per table, all DESC NULLS LAST (research/reports/lakedup_2026-12-28.md section 5A)
COMPLETENESS: dict[str, list[_Key]] = {
    "flow_3s": _FLOW,
    "flow_1m": _FLOW,
    "flow_bars": [_col("n_trades"), _sum_f64("volume", "buy_volume", "sell_volume")],
    "bars": [_col("volume"), _col("turnover")],
    "alt_series": [_col("vintage")],   # latest ALFRED vintage among peers (ISO dates sort as strings)
}

# (name, SQL) view of COMPLETENESS, kept for research.lakedup.compare
TIEBREAK: dict[str, list[tuple[str, str]]] = {t: [(k.name, k.sql) for k in ks] for t, ks in COMPLETENESS.items()}


def _spec(table: str, spec: dict[str, Any] | None) -> dict[str, Any]:
    if spec is not None:
        return spec
    from ai_trader.core.config import load

    return load().schema["tables"][table]


def value_columns(spec: dict[str, Any]) -> list[str]:
    """Stored (non-partition) columns in schema order, known_ts excluded."""
    parts = set(spec["partition_by"])
    return [c["name"] for c in spec["columns"] if c["name"] not in parts and c["name"] != "known_ts"]


def order_terms(table: str, spec: dict[str, Any] | None = None, available: Iterable[str] | None = None) -> list[str]:
    """The ORDER BY terms of row_number() OVER (PARTITION BY <pk> ...). `available`: the columns present in the files
    read; terms on a column no file has are dropped (that column is NULL in every row, so the pick is the same)."""
    spec = _spec(table, spec)
    av = None if available is None else set(available)
    ok = lambda cols: av is None or all(c in av for c in cols)  # noqa: E731
    terms = ["known_ts DESC"]
    terms += [f"{k.sql} DESC NULLS LAST" for k in COMPLETENESS.get(table, []) if ok(k.cols)]
    terms += [f'"{c}" DESC NULLS LAST' for c in value_columns(spec) if ok([c])]
    return terms


def order_by(table: str, spec: dict[str, Any] | None = None, available: Iterable[str] | None = None) -> str:
    return ", ".join(order_terms(table, spec, available))


def available_columns(con: duckdb.DuckDBPyConnection, source: str) -> set[str]:
    """Column names of a FROM source (e.g. "read_parquet([...], union_by_name = true)"); reads file footers only."""
    return {r[0] for r in con.sql(f"DESCRIBE SELECT * FROM {source}").fetchall()}


def query(con: duckdb.DuckDBPyConnection, table: str, source: str, make_sql: Callable[[str], str], params: list | None = None,
          spec: dict[str, Any] | None = None):
    """Run make_sql(order) with the full order. If DuckDB cannot bind a column that no file of `source` has (older files,
    partial test fixtures), rerun with the order restricted to the columns present: the same pick. Returns an Arrow table."""
    try:
        return con.sql(make_sql(order_by(table, spec)), params=params).to_arrow_table()
    except duckdb.BinderException:
        avail = available_columns(con, source)
        return con.sql(make_sql(order_by(table, spec, avail)), params=params).to_arrow_table()


def sort_polars(df: pl.DataFrame, table: str, spec: dict[str, Any] | None = None) -> pl.DataFrame:
    """Rows in the per-key order (first row of each key = the pick), the Polars reference of order_by."""
    spec = _spec(table, spec)
    ks = [k for k in COMPLETENESS.get(table, []) if all(c in df.columns for c in k.cols)]
    tmp = [f"__pit{i}" for i in range(len(ks))]
    vals = [c for c in value_columns(spec) if c in df.columns]
    d = df.with_columns([k.pl_expr.alias(n) for n, k in zip(tmp, ks, strict=True)])
    return d.sort(["known_ts", *tmp, *vals], descending=True, nulls_last=True, maintain_order=True).drop(tmp)


def latest(df: pl.DataFrame, table: str, spec: dict[str, Any] | None = None, as_of: Any | None = None) -> pl.DataFrame:
    """Polars reference of a point-in-time read: rows with known_ts <= as_of, one row per primary key, sorted by key."""
    spec = _spec(table, spec)
    if as_of is not None:
        df = df.filter(pl.col("known_ts") <= as_of)
    pk = list(spec["primary_key"])
    d = sort_polars(df, table, spec).with_row_index("__r")
    return d.filter(pl.col("__r") == pl.col("__r").min().over(pk)).drop("__r").sort(pk)


__all__ = ["COMPLETENESS", "READER_VERSION", "TIEBREAK", "available_columns", "latest", "order_by", "order_terms", "query",
           "sort_polars", "value_columns"]
