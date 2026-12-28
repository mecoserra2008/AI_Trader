"""LAKE-DUP audit: scan every lake table for ambiguous primary keys. READ ONLY on data/lake.

Per scan unit (a set of partitions that a primary key cannot leave, see `scan_units`) and per symbol batch:
  k  = per primary key: rows n, greatest known_ts mk, smallest known_ts, event_ts
  t  = per key with n > 1: rows at mk (n_top), distinct row values at mk (n_val), distinct files at mk (n_file)
  tie        n_top > 1                       (read_asof chooses between peers)
  benign     tie and n_val == 1              (exact duplicates: any pick gives the same row)
  ambiguous  tie and n_val > 1               (the pick changes the data)
  same_file  ambiguous and n_file == 1       (DuckDB row_number among peers: arbitrary, can change with threads)
  cross_file ambiguous and n_file > 1        (Python takes filename DESC, the Rust reader the first file: can disagree)

Outputs (scratchpad/lakedup/ by default, never the lake):
  summary_day.csv       table, unit, day, keys, rows, multi-revision keys, ties, benign, ambiguous (same / cross file),
                        median known_ts gap of resolved multi-revision keys
  amb_symbol_day.csv    table, unit, day, symbol, ambiguous keys, first / last event_ts, files
  amb_rows_<table>.parquet   every row at mk of every ambiguous key (+ filename, file_row_number)
  tmp_files.csv         stale *.parquet.tmp files in the lake (not read by any reader; disk only)

    .venv/Scripts/python.exe -m ai_trader.research.lakedup.audit [--tables flow_3s,bars] [--from 2026-12-01] [--out DIR]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pyarrow.parquet as pq

from ai_trader.core.config import load

DERIVED = ("year", "month", "date")
BATCH_ROWS = 1_000_000


def q(name: str) -> str:
    if not name.replace("_", "").isalnum():
        raise ValueError(f"invalid identifier {name!r}")
    return f'"{name}"'


@dataclass(frozen=True)
class Unit:
    table: str
    rel: str                 # lake-relative path of the unit directory
    files: tuple[Path, ...]  # *.parquet files under it (never *.parquet.tmp: no reader globs them)
    day: str | None          # the partition date when the unit is one flow day


def safe_depth(spec: dict[str, Any]) -> int:
    """Number of leading partition levels a primary key cannot cross. A level is safe when it is a key column, or a
    date part derived from event_ts while event_ts is in the key (then the partition is a function of the key)."""
    names = {c["name"] for c in spec["columns"]}
    pk = set(spec["primary_key"])
    depth = 0
    for p in spec["partition_by"]:
        if p in pk or (p in DERIVED and p not in names and "event_ts" in pk):
            depth += 1
        else:
            break
    return depth


def scan_units(root: Path, table: str, spec: dict[str, Any], since: date | None = None) -> list[Unit]:
    base = root / table
    if not base.is_dir():
        return []
    depth = safe_depth(spec)
    groups: dict[Path, list[Path]] = {}
    for f in base.rglob("*.parquet"):
        if not f.is_file():
            continue
        parts = f.parent.relative_to(base).parts
        groups.setdefault(base.joinpath(*parts[:depth]), []).append(f)
    out = []
    for d, files in sorted(groups.items()):
        rel = d.relative_to(root).as_posix()
        day = next((s.split("=", 1)[1] for s in d.parts if s.startswith("date=")), None)
        if since is not None and day is not None and date.fromisoformat(day) < since:
            continue
        out.append(Unit(table, rel, tuple(sorted(files)), day))
    return out


def file_rows(files: Sequence[Path]) -> int:
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def _flist(files: Sequence[Path]) -> str:
    return "[" + ", ".join("'" + f.as_posix().replace("'", "''") + "'" for f in files) + "]"


def connect(tmp: Path | None, mem: str = "600MB", threads: int = 1) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{mem}'; SET threads = {threads}; SET TimeZone = 'UTC'; SET preserve_insertion_order = false")
    if tmp is not None:
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    return con


def scan_batch(con: duckdb.DuckDBPyConnection, unit: Unit, spec: dict[str, Any], symbols: Sequence[str] | None) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """(summary by day, ambiguous keys by symbol-day, ambiguous rows) for one unit and symbol batch."""
    names = [c["name"] for c in spec["columns"]]
    parts = set(spec["partition_by"])
    vals = [c for c in names if c not in parts]                       # the values stored in the files
    pk = list(spec["primary_key"])
    pkc = ", ".join(q(c) for c in pk)
    sym_col = "symbol" if "symbol" in names else ("entity" if "entity" in names else None)
    where = ""
    params: list[Any] = []
    if symbols is not None and sym_col:
        where = f"WHERE {q(sym_col)} IN (SELECT unnest(?))"
        params = [list(symbols)]
    # No materialised copy of the rows: pass 1 reads only the key columns and known_ts, pass 2 only the keys with more
    # than one row (one day of 2026-12-10..17 flow_3s is ~12-18M rows, nearly every key twice).
    src = (f"read_parquet({_flist(unit.files)}, hive_partitioning = true, hive_types_autocast = false, union_by_name = true, "
           f"filename = true, file_row_number = true)")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE k AS
        SELECT {pkc}, count(*) AS n, max(known_ts) AS mk, min(known_ts) AS mn, max(event_ts) AS ev
        FROM {src} {where} GROUP BY {pkc}""", params)
    con.execute(f"CREATE OR REPLACE TEMP TABLE dk AS SELECT {pkc}, mk FROM k WHERE n > 1")
    h = "hash(" + ", ".join("s." + q(c) for c in vals) + ")"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE t AS
        SELECT {pkc}, count(*) AS n_top, count(DISTINCT h) AS n_val, count(DISTINCT fh) AS n_file
        FROM (SELECT {', '.join('s.' + q(c) for c in pk)}, {h} AS h, hash(s.filename) AS fh
              FROM {src} s JOIN dk USING ({pkc}) WHERE s.known_ts = dk.mk)
        GROUP BY {pkc} HAVING count(*) > 1""")
    summ = pl.from_arrow(con.sql(f"""
        SELECT CAST(k.ev AS DATE)::VARCHAR AS day, count(*) AS keys, sum(k.n)::BIGINT AS rows,
               count(*) FILTER (WHERE k.n > 1) AS multi,
               count(*) FILTER (WHERE t.n_top IS NOT NULL) AS ties,
               count(*) FILTER (WHERE t.n_val = 1) AS benign,
               count(*) FILTER (WHERE t.n_val > 1) AS ambiguous,
               count(*) FILTER (WHERE t.n_val > 1 AND t.n_file = 1) AS amb_same_file,
               count(*) FILTER (WHERE t.n_val > 1 AND t.n_file > 1) AS amb_cross_file,
               median(epoch_ms(k.mk) - epoch_ms(k.mn)) FILTER (WHERE k.n > 1 AND t.n_top IS NULL) AS gap_ms_med
        FROM k LEFT JOIN t USING ({pkc}) GROUP BY 1 ORDER BY 1""").to_arrow_table())
    sym_expr = f"k.{q(sym_col)}" if sym_col else "NULL"
    by_sym = pl.from_arrow(con.sql(f"""
        SELECT CAST(k.ev AS DATE)::VARCHAR AS day, CAST({sym_expr} AS VARCHAR) AS symbol, count(*) AS ambiguous,
               min(k.ev) AS first_event_ts, max(k.ev) AS last_event_ts
        FROM k JOIN t USING ({pkc}) WHERE t.n_val > 1 GROUP BY 1, 2 ORDER BY 1, 2""").to_arrow_table())
    rows = pl.from_arrow(con.sql(f"""
        SELECT s.*, t.n_top, t.n_val, t.n_file FROM (SELECT * FROM {src} {where}) s JOIN dk USING ({pkc}) JOIN t USING ({pkc})
        WHERE t.n_val > 1 AND s.known_ts = dk.mk ORDER BY {', '.join('s.' + q(c) for c in pk)}, s.filename, s.file_row_number""",
        params=params).to_arrow_table()).drop([c for c in ("year", "month", "date") if c not in names], strict=False)
    if rows.height and by_sym.height:
        files = (rows.with_columns(pl.col("event_ts").dt.date().cast(pl.Utf8).alias("day"),
                                   pl.col(sym_col).cast(pl.Utf8).alias("symbol") if sym_col else pl.lit(None, pl.Utf8).alias("symbol"),
                                   pl.col("filename").str.replace_all("\\\\", "/").str.split("/").list.last().alias("file"))
                 .group_by("day", "symbol").agg(pl.col("file").unique().sort().str.join(";").alias("files")))
        by_sym = by_sym.join(files, on=["day", "symbol"], how="left", nulls_equal=True)
    elif by_sym.height:
        by_sym = by_sym.with_columns(pl.lit(None, pl.Utf8).alias("files"))
    for c in ("k", "dk", "t"):
        con.execute(f"DROP TABLE IF EXISTS {c}")
    return summ, by_sym, rows


def symbol_batches(con: duckdb.DuckDBPyConnection, unit: Unit, spec: dict[str, Any], batch_rows: int = BATCH_ROWS) -> list[list[str] | None]:
    names = {c["name"] for c in spec["columns"]}
    sym_col = "symbol" if "symbol" in names else ("entity" if "entity" in names else None)
    n = file_rows(unit.files)
    if sym_col is None or n <= batch_rows or sym_col in spec["partition_by"]:
        return [None]
    syms = [r[0] for r in con.sql(f"SELECT DISTINCT {q(sym_col)} FROM read_parquet({_flist(unit.files)}, hive_partitioning = false, union_by_name = true) ORDER BY 1").fetchall()]
    per = max(1, int(batch_rows / max(1.0, n / max(1, len(syms)))))
    return [syms[i:i + per] for i in range(0, len(syms), per)]


def tmp_files(root: Path) -> pl.DataFrame:
    rows = [{"path": p.relative_to(root).as_posix(), "mb": p.stat().st_size / 1e6, "mtime": time.strftime("%Y-%m-%d %H:%M", time.gmtime(p.stat().st_mtime))}
            for p in root.rglob("*.parquet.tmp") if p.is_file()]
    return pl.DataFrame(rows, schema={"path": pl.Utf8, "mb": pl.Float64, "mtime": pl.Utf8})


def audit(root: Path, schema: dict[str, Any], out: Path, tables: Sequence[str] | None = None, since: date | None = None,
          mem: str = "600MB", log=sys.stdout, resume: bool = True) -> dict[str, pl.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    con = connect(out / "duckdb_tmp", mem=mem)
    done_dir = out / "units"
    done_dir.mkdir(exist_ok=True)
    summaries, syms = [], []
    for table, spec in schema["tables"].items():
        if tables and table not in tables:
            continue
        units = scan_units(root, table, spec, since)
        amb_rows = []
        t0 = time.time()
        for u in units:
            # checkpoint per unit (a cold unit's result does not change; the current day is rescanned on a rerun)
            ck = done_dir / (u.rel.replace("/", "__").replace("=", "-") + ".parquet")
            parts = []
            if ck.is_file() and resume:
                parts = [pl.read_parquet(ck)]
            else:
                t1 = time.time()
                for batch in symbol_batches(con, u, spec):
                    s, b, r = scan_batch(con, u, spec, batch)
                    parts.append(pl.concat([s.with_columns(pl.lit("summary").alias("_kind")),
                                            b.with_columns(pl.lit("by_symbol").alias("_kind")),
                                            r.with_columns(pl.lit("rows").alias("_kind"))], how="diagonal_relaxed"))
                parts = [pl.concat(parts, how="diagonal_relaxed")] if parts else []
                if parts:
                    parts[0].write_parquet(ck)
                log.write(f"  {u.rel}: {len(u.files)} files, {time.time() - t1:.0f} s\n")
                log.flush()
            for x in parts:
                k = x["_kind"]
                summaries.append(x.filter(k == "summary").select("day", "keys", "rows", "multi", "ties", "benign", "ambiguous", "amb_same_file",
                                                                  "amb_cross_file", "gap_ms_med").with_columns(pl.lit(table).alias("table"), pl.lit(u.rel).alias("unit")))
                b = x.filter(k == "by_symbol")
                if b.height:
                    syms.append(b.select([c for c in ("day", "symbol", "ambiguous", "first_event_ts", "last_event_ts", "files") if c in b.columns])
                                .with_columns(pl.lit(table).alias("table"), pl.lit(u.rel).alias("unit")))
                r = x.filter(k == "rows")
                if r.height:
                    keep = [c["name"] for c in spec["columns"]] + ["filename", "file_row_number", "n_top", "n_val", "n_file"]
                    amb_rows.append(r.select([c for c in keep if c in r.columns]))
        if amb_rows:
            pl.concat(amb_rows, how="diagonal_relaxed").write_parquet(out / f"amb_rows_{table}.parquet")
        log.write(f"{table}: {len(units)} units, {time.time() - t0:.0f} s\n")
        log.flush()
    con.close()
    summ = (pl.concat(summaries, how="diagonal_relaxed") if summaries else pl.DataFrame())
    if summ.height:
        summ = (summ.group_by("table", "unit", "day")
                .agg(pl.col("keys", "rows", "multi", "ties", "benign", "ambiguous", "amb_same_file", "amb_cross_file").sum(),
                     pl.col("gap_ms_med").median())
                .sort("table", "unit", "day"))
    by_sym = pl.concat(syms, how="diagonal_relaxed").sort("table", "day", "symbol") if syms else pl.DataFrame()
    tmp = tmp_files(root)
    summ.write_csv(out / "summary_day.csv")
    if by_sym.height:
        by_sym.with_columns(pl.col("first_event_ts", "last_event_ts").cast(pl.Utf8)).write_csv(out / "amb_symbol_day.csv")
    tmp.write_csv(out / "tmp_files.csv")
    return {"summary": summ, "by_symbol": by_sym, "tmp": tmp}


def _cli(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lakedup.audit")
    ap.add_argument("--tables", default="", help="comma-separated; default all tables in config/schema.yaml")
    ap.add_argument("--from", dest="since", default=None, help="flow days from this date (YYYY-MM-DD); other tables are scanned whole")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mem", default="600MB")
    a = ap.parse_args(argv)
    cfg = load()
    out = Path(a.out) if a.out else cfg.root / "scratchpad" / "lakedup"
    res = audit(cfg.lake_dir, cfg.schema, out, [t for t in a.tables.split(",") if t] or None,
                date.fromisoformat(a.since) if a.since else None, mem=a.mem)
    s = res["summary"]
    if s.height:
        tot = s.group_by("table").agg(pl.col("keys", "rows", "multi", "ties", "benign", "ambiguous", "amb_same_file", "amb_cross_file").sum()).sort("table")
        with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=200):
            sys.stdout.write(f"{tot}\n")
    sys.stdout.write(f"stale .parquet.tmp files: {res['tmp'].height} ({res['tmp']['mb'].sum():.0f} MB)\nout: {out}\n")


if __name__ == "__main__":
    _cli()
