"""LAKE-DUP (2026-12-28): the read-only ambiguous-key audit and the proposed deterministic tie-break, offline.

Synthetic lake (real Lake.write on a tmp root, real config/schema.yaml): flow_3s keys with
  - two copies at the same known_ts in ONE file with different values      -> ambiguous, same file
  - two copies at the same known_ts in two files with different values      -> ambiguous, cross file
  - exact duplicates at the same known_ts                                   -> benign tie
  - two revisions with different known_ts                                   -> resolved (not a tie)
plus an alt_series key with several ALFRED vintages at one known_ts and a stale *.parquet.tmp file.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import duckdb
import polars as pl
import pytest

from ai_trader.core.config import load
from ai_trader.research.lakedup import audit as la
from ai_trader.research.lakedup import compare as lc
from ai_trader.storage.lake import Lake

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
SCHEMA = load().schema


def _flow(sym: str, k: int, n_buy: int, buy_vol: float, known_lag_ms: int = 0, book_updates: int = 10, obi: float = 0.1,
          open_: float = 100.0) -> dict:
    ts = T0 + timedelta(seconds=3 * k)
    return {"venue": "bybit", "category": "linear", "symbol": sym, "event_ts": ts, "open": open_, "high": 100.5, "low": 99.5,
            "close": 100.0 + 0.01 * n_buy, "vwap": 100.0, "buy_vol": buy_vol, "sell_vol": 1.0, "buy_notional": buy_vol * 100,
            "sell_notional": 100.0, "n_buy": n_buy, "n_sell": 1, "max_trade": buy_vol, "mid": 100.0, "spread_bps": 1.0,
            "obi_l1": obi, "book_cov": 1.0, "book_updates": book_updates,
            "known_ts": ts + timedelta(seconds=3, milliseconds=known_lag_ms)}


def _frame(rows: list[dict]) -> pl.DataFrame:
    f32 = ["buy_vol", "sell_vol", "buy_notional", "sell_notional", "max_trade", "spread_bps", "obi_l1", "book_cov"]
    i32 = ["n_buy", "n_sell", "book_updates"]
    return (pl.DataFrame(rows)
            .with_columns(pl.col(f32).cast(pl.Float32), pl.col(i32).cast(pl.Int32),
                          pl.col("event_ts", "known_ts").dt.cast_time_unit("ms")))


@pytest.fixture()
def lake(tmp_path):
    root = tmp_path / "lake"
    lk = Lake(root=root)
    base = [_flow(s, k, 5, 2.0) for s in ("AAAUSDT", "BBBUSDT", "CCCUSDT") for k in range(40)]
    # the more complete copies have a LOWER open, so the content order alone would pick the other copy
    # file 1: base rows + same-file ambiguous copies (AAA k=1,2) + exact duplicate (AAA k=3)
    f1 = base + [_flow("AAAUSDT", 1, 7, 3.0, open_=99.0), _flow("AAAUSDT", 2, 5, 2.0, obi=0.4), _flow("AAAUSDT", 3, 5, 2.0)]
    lk.write("flow_3s", _frame(f1))
    # file 2: cross-file ambiguous copy (BBB k=5), a later revision (CCC k=6: fewer trades but later known_ts)
    lk.write("flow_3s", _frame([_flow("BBBUSDT", 5, 9, 4.0, open_=99.0), _flow("CCCUSDT", 6, 1, 0.5, known_lag_ms=900)]))
    # alt_series: four vintages of one projection, same known_ts (as FRED GDPPOT), different values
    ev = datetime(2026, 4, 1, tzinfo=UTC)
    alt = pl.DataFrame({"source": "fred", "series_id": "GDPPOT", "entity": "us", "event_ts": [ev] * 4,
                        "value": [1.0, 2.0, 3.0, 4.0], "vintage": ["2019-01-28", "2025-01-17", "2016-01-25", "2021-02-01"],
                        "pit_quality": "vintage", "known_ts": [ev + timedelta(days=1)] * 4}).with_columns(pl.col("event_ts", "known_ts").dt.cast_time_unit("ms"))
    lk.write("alt_series", alt)
    d = root / "flow_3s" / "venue=bybit" / "category=linear" / "date=2026-12-10"
    (d / "part-1-stale.parquet.tmp").write_bytes(b"not parquet")   # must be ignored (no reader globs *.tmp)
    return lk


def _snapshot(root):
    return sorted((p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file())


def test_safe_depth_follows_the_primary_key():
    t = SCHEMA["tables"]
    assert la.safe_depth(t["flow_3s"]) == 3            # venue, category, date (= f(event_ts), event_ts in pk)
    assert la.safe_depth(t["bars"]) == 4
    assert la.safe_depth(t["trades_raw"]) == 2         # date is not a function of (venue, symbol, trade_id)
    assert la.safe_depth(t["instruments"]) == 1
    assert la.safe_depth(t["alt_series"]) == 2


def test_scan_units_skip_tmp_files(lake):
    units = la.scan_units(lake.root, "flow_3s", SCHEMA["tables"]["flow_3s"])
    assert len(units) == 1 and units[0].day == "2026-12-10"
    assert len(units[0].files) == 2 and all(f.suffix == ".parquet" for f in units[0].files)
    assert la.tmp_files(lake.root).height == 1


def test_audit_counts_and_is_read_only(lake, tmp_path):
    before = _snapshot(lake.root)
    out = tmp_path / "out"
    res = la.audit(lake.root, SCHEMA, out, ["flow_3s", "alt_series"], log=open(os.devnull, "w"))
    assert _snapshot(lake.root) == before                      # nothing in the lake changed
    s = res["summary"]
    f = s.filter(pl.col("table") == "flow_3s").row(0, named=True)
    assert f["keys"] == 120 and f["rows"] == 125
    assert f["multi"] == 5                                     # AAA 1,2,3 ; BBB 5 ; CCC 6
    assert f["ties"] == 4 and f["benign"] == 1                 # CCC 6 is resolved by known_ts
    assert f["ambiguous"] == 3 and f["amb_same_file"] == 2 and f["amb_cross_file"] == 1
    a = s.filter(pl.col("table") == "alt_series").row(0, named=True)
    assert a["ambiguous"] == 1 and a["amb_same_file"] == 1
    rows = pl.read_parquet(out / "amb_rows_flow_3s.parquet")
    assert rows.height == 6 and set(rows["symbol"]) == {"AAAUSDT", "BBBUSDT"}
    b = res["by_symbol"].filter(pl.col("table") == "flow_3s").sort("symbol")
    assert b["ambiguous"].to_list() == [2, 1] and all(x for x in b["files"])
    assert (out / "summary_day.csv").is_file() and (out / "tmp_files.csv").is_file()


def test_symbol_batches_give_the_same_counts(lake, tmp_path):
    spec = SCHEMA["tables"]["flow_3s"]
    u = la.scan_units(lake.root, "flow_3s", spec)[0]
    con = la.connect(None)
    whole = la.scan_batch(con, u, spec, None)[0]
    batches = la.symbol_batches(con, u, spec, batch_rows=40)
    assert len(batches) == 3
    parts = pl.concat([la.scan_batch(con, u, spec, b)[0] for b in batches])
    cols = ["keys", "rows", "multi", "ties", "benign", "ambiguous", "amb_same_file", "amb_cross_file"]
    assert parts.select(pl.col(cols).sum()).row(0) == whole.select(pl.col(cols).sum()).row(0)


def _read_all(lake: Lake, table: str) -> pl.DataFrame:
    spec = lake.spec(table)
    cols = [c["name"] for c in spec["columns"]]
    q = f"SELECT {', '.join(cols)} FROM read_parquet('{lake._glob(table)}', hive_partitioning = true, union_by_name = true)"
    return pl.from_arrow(lake.con.sql(q).to_arrow_table())


def _sql_pick(lake: Lake, table: str, threads: int, as_of: datetime) -> pl.DataFrame:
    """The proposed Lake.read_asof ORDER BY (compare.order_sql) run in DuckDB."""
    spec = lake.spec(table)
    cols = [c["name"] for c in spec["columns"]]
    pk = ", ".join(f'"{k}"' for k in spec["primary_key"])
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {threads}; SET TimeZone = 'UTC'")
    q = f"""SELECT {', '.join(cols)} FROM (
              SELECT *, row_number() OVER (PARTITION BY {pk} ORDER BY {lc.order_sql(table, spec)}) AS _rn
              FROM read_parquet('{lake._glob(table)}', hive_partitioning = true, union_by_name = true) WHERE known_ts <= ?)
            WHERE _rn = 1 ORDER BY {pk}"""
    return pl.from_arrow(con.sql(q, params=[as_of]).to_arrow_table())


def test_resolve_is_deterministic_and_prefers_the_more_complete_copy(lake):
    spec = lake.spec("flow_3s")
    df = _read_all(lake, "flow_3s")
    ref = lc.resolve(df, "flow_3s", spec)
    for seed in range(5):                                      # row order / file layout does not matter
        assert lc.resolve(df.sample(fraction=1.0, shuffle=True, seed=seed), "flow_3s", spec).equals(ref)
    k = lambda s, i: ref.filter((pl.col("symbol") == s) & (pl.col("event_ts") == T0 + timedelta(seconds=3 * i)))  # noqa: E731
    assert k("AAAUSDT", 1)["n_buy"].item() == 7                # more trades wins the tie
    assert k("BBBUSDT", 5)["n_buy"].item() == 9                # cross-file: same rule, not the file name
    assert abs(k("AAAUSDT", 2)["obi_l1"].item() - 0.4) < 1e-6  # equal trades / volume / updates: content order (DESC)
    assert k("CCCUSDT", 6)["n_buy"].item() == 1                # a later known_ts still beats completeness
    assert ref.height == 120


def test_proposed_sql_matches_the_reference_at_any_thread_count(lake):
    spec = lake.spec("flow_3s")
    as_of = T0 + timedelta(hours=1)
    ref = lc.resolve(_read_all(lake, "flow_3s"), "flow_3s", spec, as_of).select([c["name"] for c in spec["columns"]])
    for threads in (1, 4):
        got = _sql_pick(lake, "flow_3s", threads, as_of)
        assert got.height == ref.height
        assert got.select("symbol", "event_ts", "n_buy", "obi_l1", "known_ts").equals(ref.select("symbol", "event_ts", "n_buy", "obi_l1", "known_ts"))


def test_point_in_time_before_the_later_revision(lake):
    spec = lake.spec("flow_3s")
    ts6 = T0 + timedelta(seconds=18)
    early = ts6 + timedelta(seconds=3, milliseconds=500)      # first copy known, the revision (900 ms) not yet
    r = lc.resolve(_read_all(lake, "flow_3s"), "flow_3s", spec, early)
    assert r["known_ts"].max() <= early
    assert r.filter((pl.col("symbol") == "CCCUSDT") & (pl.col("event_ts") == ts6))["n_buy"].item() == 5


def test_alt_series_tiebreak_takes_the_latest_vintage(lake):
    spec = lake.spec("alt_series")
    r = lc.resolve(_read_all(lake, "alt_series"), "alt_series", spec)
    assert r.height == 1 and r["vintage"].item() == "2025-01-17" and r["value"].item() == 2.0
    got = _sql_pick(lake, "alt_series", 2, datetime(2027, 1, 1, tzinfo=UTC))
    assert got["vintage"].item() == "2025-01-17"


def test_pairs_and_characterise(lake):
    df = _read_all(lake, "flow_3s").with_columns(pl.lit("f").alias("filename"))
    top = df.filter(pl.col("known_ts") == pl.col("known_ts").max().over("venue", "category", "symbol", "event_ts"))
    top = top.filter(pl.len().over("venue", "category", "symbol", "event_ts") == 2)
    p = lc.pairs(top, ["venue", "category", "symbol", "event_ts"])
    assert p.height == 4                                        # AAA 1, 2, 3 (exact dup) ; BBB 5
    c = lc.characterise_flow(p)
    assert c["pairs"] == 4 and c["trade_pairs"] == 2 and c["trade_pairs_dn_gt0"] == 1.0
    assert c["share_book_only_diff"] == 0.25 and c["same_file"] == 1.0
