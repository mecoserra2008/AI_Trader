"""Build the shared Python/Rust tie-break fixture (LAKE-TIEBREAK, 2026-12-28).

    uv run python tests/fixtures/lakedup/make_fixture.py

Writes tests/fixtures/lakedup/lake/{bars,instruments}/... (two files per partition, fixed names) with Lake.write, and
expected.json = what Lake.read_asof returns at AS_OF. Both tests/test_lake_tiebreak.py (Python) and
crates/atx/src/lake_read.rs (`golden_fixture_matches_python`) assert their readers return expected.json, so the two
readers agree on the same files. Regenerate only when the order in storage/pit_order.py changes on purpose.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from ai_trader.storage.lake import Lake

HERE = Path(__file__).resolve().parent
T0 = datetime(2026, 12, 10, 0, tzinfo=UTC)
H = timedelta(hours=1)
AS_OF = T0 + 30 * H


def bar(sym: str, k: int, close: float, volume: float | None, turnover: float | None, lag_h: float = 1.0, high: float | None = None) -> dict:
    ts = T0 + k * H
    return {"venue": "bybit", "price_type": "last", "freq": "1h", "symbol": sym, "event_ts": ts, "close_ts": ts + H,
            "open": 100.0, "high": high if high is not None else max(close, 100.0) + 1.0, "low": 99.0, "close": close,
            "volume": volume, "turnover": turnover, "known_ts": ts + timedelta(hours=lag_h)}


# (file a rows, file b rows). The comments name what each key checks; the pick is the row marked <-.
FILE_A = [
    bar("AAAUSDT", 0, 101.0, 10.0, 1000.0),                    # cross-file tie: less volume, higher close
    bar("AAAUSDT", 1, 100.5, 20.0, 2000.0),                    # same-file tie: equal volume, less turnover
    bar("AAAUSDT", 1, 100.4, 20.0, 3000.0),                    # <- more turnover
    bar("AAAUSDT", 2, 100.0, None, 900.0),                     # NULL volume loses (NULLS LAST)
    bar("AAAUSDT", 3, 102.0, 30.0, 3000.0),                    # equal completeness: content order (close DESC)
    bar("AAAUSDT", 4, 100.0, 99.0, 9900.0),                    # earlier revision with more volume
    bar("AAAUSDT", 5, 100.0, 7.0, 700.0, lag_h=1.0),           # <- known at t+1h (the t+20h revision is after AS_OF... see b)
    bar("AAAUSDT", 6, 100.0, 1e9, 1e11),                       # NaN volume (file b) ranks above every number
    bar("BBBUSDT", 0, 50.0, 5.0, 250.0),                       # exact duplicate (benign)
]
FILE_B = [
    bar("AAAUSDT", 0, 100.0, 50.0, 5000.0),                    # <- more volume wins despite the lower close
    bar("AAAUSDT", 2, 100.0, 5.0, 500.0),                      # <- non-null volume
    bar("AAAUSDT", 3, 103.0, 30.0, 3000.0),                    # <- higher close
    bar("AAAUSDT", 4, 100.0, 1.0, 100.0, lag_h=2.0),           # <- later known_ts beats completeness
    bar("AAAUSDT", 5, 100.0, 1.0, 100.0, lag_h=40.0),          # known after AS_OF: invisible
    bar("AAAUSDT", 6, 100.0, float("nan"), 1.0),               # <- NaN volume (DuckDB / Polars: NaN > every number)
    bar("BBBUSDT", 0, 50.0, 5.0, 250.0),                       # exact duplicate
]


def inst(sym: str, status: str, tick: float, lag_h: float = 1.0) -> dict:
    ts = T0
    return {"venue": "bybit", "category": "linear", "symbol": sym, "base": sym[:-4], "quote": "USDT", "settle": "USDT",
            "contract_type": "LinearPerpetual", "symbol_type": "", "status": status, "launch_ts": T0 - 100 * H,
            "tick_size": tick, "qty_step": 0.001, "min_qty": 0.001, "max_qty": 1000.0, "max_mkt_qty": 100.0,
            "min_notional": 5.0, "max_leverage": 50.0, "funding_interval_min": 480, "event_ts": ts,
            "known_ts": ts + timedelta(hours=lag_h)}


INST_A = [inst("AAAUSDT", "PreLaunch", 0.01), inst("BBBUSDT", "Trading", 0.01), inst("CCCUSDT", "Trading", 0.5, lag_h=2.0)]
INST_B = [inst("AAAUSDT", "Trading", 0.01),                    # <- status 'Trading' > 'PreLaunch' (content order)
          inst("BBBUSDT", "Trading", 0.1),                     # <- tick_size 0.1 > 0.01
          inst("CCCUSDT", "Trading", 0.05, lag_h=1.0)]         # earlier revision: CCC keeps 0.5 (later known_ts)


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col([c for c in ("event_ts", "known_ts", "close_ts", "launch_ts") if c in rows[0]]).dt.cast_time_unit("ms"))


def build(dest: Path) -> None:
    lake_dir = dest / "lake"
    if lake_dir.exists():
        shutil.rmtree(lake_dir)
    with tempfile.TemporaryDirectory() as td:
        lk = Lake(root=Path(td))
        for table, files in (("bars", (FILE_A, FILE_B)), ("instruments", (INST_A, INST_B))):
            for name, rows in zip(("part-1000-a.parquet", "part-2000-b.parquet"), files, strict=True):
                for p in lk.write(table, _frame(rows)):
                    out = lake_dir / p.relative_to(lk.root).parent / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(p, out)
    lk = Lake(root=lake_dir)
    b = lk.read_asof("bars", AS_OF).sort("symbol", "event_ts")
    i = lk.read_asof("instruments", AS_OF, filters={"category": "linear"}).sort("symbol")
    ms = lambda t: int(t.timestamp() * 1000)  # noqa: E731
    flt = lambda x: None if x is None else ("NaN" if x != x else x)  # noqa: E731
    expected = {
        "as_of_ms": ms(AS_OF),
        "from_ms": ms(T0),
        "bars": [{"symbol": r["symbol"], "ts": ms(r["event_ts"]), "close_ts": ms(r["close_ts"]), "known_ts": ms(r["known_ts"]),
                  "open": r["open"], "high": r["high"], "low": r["low"], "close": r["close"], "volume": flt(r["volume"]),
                  "turnover": flt(r["turnover"])} for r in b.iter_rows(named=True)],
        "instruments": [{"symbol": r["symbol"], "status": r["status"], "tick_size": r["tick_size"], "known_ts": ms(r["known_ts"])}
                        for r in i.iter_rows(named=True)],
    }
    (dest / "expected.json").write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build(HERE)
    print((HERE / "expected.json").read_text(encoding="utf-8"))
