"""LAKE-TIEBREAK (2026-12-28, LAKEDUP fix A): one deterministic per-key revision order in every point-in-time reader.

Order: known_ts DESC, completeness DESC (flow: trades, volume, book updates, book_cov; flow_bars: n_trades; bars: volume,
turnover; alt_series: vintage), every stored value column DESC NULLS LAST; never file names (storage/pit_order.py).

  (a) point in time: the candidate rows of a key are exactly those with known_ts <= as_of, and rows known later change
      nothing;
  (b) stable: identical bytes for 1 vs 4 DuckDB threads, permuted file names and after compaction;
  (c) Python and Rust agree: tests/fixtures/lakedup (the Rust side is lake_read.rs `golden_fixture_matches_python`);
  (d) no change on non-tied keys: byte-identical to the old reader (known_ts DESC, filename DESC) on real-lake slices
      outside 2026-12-09..18 (skipped without data/lake);
  (e) on the tied window the more complete copy is picked (synthetic, and the real 12-14 flow_3s when present);
plus: every reader that picks a latest revision (rollup_day, FlowLake, desk snapshot / challenge) agrees with
Lake.read_asof, and `flow maintain` takes a run lock so a second copy exits without touching the lake.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl
import pytest

from ai_trader.core.config import load
from ai_trader.desk import snapshot as SN
from ai_trader.desk.challenge import Data
from ai_trader.desk.public import Http
from ai_trader.storage import flow, pit_order, repair
from ai_trader.storage.lake import Lake
from ai_trader.tools.market_state import FlowLake

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
DAY = "2026-11-01"
FIX = Path(__file__).parent / "fixtures" / "lakedup"
REAL = load().lake_dir
PK3 = ["venue", "category", "symbol", "event_ts"]


def _row(sym: str, k: int, n_buy: int = 5, buy_vol: float = 2.0, lag_ms: int = 0, book_updates: int = 10, obi: float = 0.1,
         open_: float = 100.0, book_cov: float = 1.0) -> dict:
    ts = T0 + timedelta(seconds=3 * k)
    return {"venue": "bybit", "category": "linear", "symbol": sym, "event_ts": ts, "open": open_, "high": 100.5, "low": 99.5,
            "close": 100.0 + 0.01 * n_buy, "vwap": 100.0, "buy_vol": buy_vol, "sell_vol": 1.0, "buy_notional": buy_vol * 100,
            "sell_notional": 100.0, "n_buy": n_buy, "n_sell": 1, "max_trade": buy_vol, "mid": 100.0, "spread_bps": 1.0,
            "obi_l1": obi, "obi_5": obi, "depth_bid_25": 10.0, "depth_ask_25": 12.0, "book_cov": book_cov,
            "book_updates": book_updates, "known_ts": ts + timedelta(seconds=3, milliseconds=lag_ms)}


def _frame(rows: list[dict]) -> pl.DataFrame:
    f32 = ["buy_vol", "sell_vol", "buy_notional", "sell_notional", "max_trade", "spread_bps", "obi_l1", "obi_5",
           "depth_bid_25", "depth_ask_25", "book_cov"]
    return (pl.DataFrame(rows).with_columns(pl.col(f32).cast(pl.Float32), pl.col("n_buy", "n_sell", "book_updates").cast(pl.Int32),
                                            pl.col("event_ts", "known_ts").dt.cast_time_unit("ms")))


# Three flush files of one day. The more complete copy of each tie sits in the EARLIER file and has the LOWER open, so
# neither the old `filename DESC` nor the content order alone would pick it.
BASE = [_row(s, k) for s in ("AAAUSDT", "BBBUSDT") for k in range(60)]
F1 = BASE + [_row("AAAUSDT", 1, n_buy=9, buy_vol=4.0, open_=99.0),          # same-file tie: more trades
             _row("AAAUSDT", 2, book_updates=30, open_=99.0),                # equal trades / volume: more book updates
             _row("AAAUSDT", 3, book_cov=1.0, open_=99.0)]                    # base copy of k=3 has book_cov 1.0 too: see F2
F2 = [_row("BBBUSDT", 5, n_buy=1, buy_vol=0.5, open_=101.0),                  # cross-file tie: the LATER file has fewer trades
      _row("AAAUSDT", 3, book_cov=0.5, open_=101.0),                          # lower book_cov: loses
      _row("AAAUSDT", 4, obi=0.4),                                            # equal completeness: content (obi DESC)
      _row("BBBUSDT", 6, n_buy=1, buy_vol=0.5, lag_ms=900)]                   # later known_ts with fewer trades: WINS
F3 = [_row("AAAUSDT", 7, n_buy=50, buy_vol=9.0, lag_ms=60_000),              # a revision known one minute later
      _row("BBBUSDT", 8, n_buy=1, buy_vol=0.5, open_=101.0)]                  # cross-file, later file less complete


def _write(root: Path, files=(F1, F2, F3)) -> Lake:
    """One flush file per list, renamed part-<1000+i> so the name order is the write order (Lake.write names by ms)."""
    lk = Lake(root=root)
    for i, rows in enumerate(files):
        for f in lk.write("flow_3s", _frame(rows)):
            f.rename(f.with_name(f"part-{1000 + i}-f{i}.parquet"))
    return lk


def _day_dir(root: Path) -> Path:
    return root / "flow_3s" / "venue=bybit" / "category=linear" / f"date={DAY}"


def _bytes(df: pl.DataFrame) -> bytes:
    b = io.BytesIO()
    df.write_ipc(b)
    return b.getvalue()


def _all_rows(root: Path, table: str = "flow_3s") -> pl.DataFrame:
    spec = load().schema["tables"][table]
    cols = ", ".join(f'"{c["name"]}"' for c in spec["columns"])
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return pl.from_arrow(con.sql(f"SELECT {cols} FROM read_parquet('{root.as_posix()}/{table}/**/*.parquet', hive_partitioning = true, "
                                 f"union_by_name = true)").to_arrow_table())


def _old_read(lk: Lake, table: str, as_of: datetime, where: str = "TRUE", params: list | None = None, files: str | None = None) -> pl.DataFrame:
    """The reader before LAKE-TIEBREAK: known_ts DESC, filename DESC."""
    spec = lk.spec(table)
    cols = ", ".join(f'"{c["name"]}"' for c in spec["columns"])
    pk = ", ".join(f'"{k}"' for k in spec["primary_key"])
    src = files or f"'{lk._glob(table)}'"
    sql = f"""SELECT {cols} FROM (SELECT *, row_number() OVER (PARTITION BY {pk} ORDER BY known_ts DESC, filename DESC) AS _rn
              FROM read_parquet({src}, hive_partitioning = true, union_by_name = true, filename = true)
              WHERE known_ts <= ? AND {where}) WHERE _rn = 1 ORDER BY {pk}"""
    return pl.from_arrow(lk.con.sql(sql, params=[as_of, *(params or [])]).to_arrow_table())


def _key(df: pl.DataFrame, sym: str, k: int) -> dict:
    return df.filter((pl.col("symbol") == sym) & (pl.col("event_ts") == T0 + timedelta(seconds=3 * k))).row(0, named=True)


AS_OF = T0 + timedelta(hours=2)


def _no_network(url: str) -> bytes:
    raise RuntimeError(f"no network in tests: {url}")


# ------------------------------------------------------------------ the order itself

def test_order_terms_shape():
    spec = load().schema["tables"]["flow_3s"]
    t = pit_order.order_terms("flow_3s", spec)
    assert t[0] == "known_ts DESC" and not any("filename" in x for x in t)
    assert t[1].startswith('(CAST("n_buy" AS BIGINT) + CAST("n_sell" AS BIGINT))') and t[3] == '"book_updates" DESC NULLS LAST'
    assert t[5:] == [f'"{c}" DESC NULLS LAST' for c in pit_order.value_columns(spec)]
    assert "known_ts" not in pit_order.value_columns(spec) and "date" not in pit_order.value_columns(spec)
    # a column no file has is dropped from the order (it would be NULL in every row: same pick)
    t2 = pit_order.order_terms("flow_3s", spec, available=["known_ts", "n_buy", "n_sell", "close"])
    assert t2 == ["known_ts DESC", '(CAST("n_buy" AS BIGINT) + CAST("n_sell" AS BIGINT)) DESC NULLS LAST', '"close" DESC NULLS LAST',
                  '"n_buy" DESC NULLS LAST', '"n_sell" DESC NULLS LAST']
    assert pit_order.order_terms("funding")[1:] == ['"symbol" DESC NULLS LAST', '"event_ts" DESC NULLS LAST', '"rate" DESC NULLS LAST']


# ------------------------------------------------------------------ (e) the more complete copy, (a) point in time

def test_tied_keys_pick_the_more_complete_copy(tmp_path):
    lk = _write(tmp_path / "lake")
    r = lk.read_asof("flow_3s", AS_OF)
    assert r.height == 120
    assert _key(r, "AAAUSDT", 1)["n_buy"] == 9                       # more trades (same file)
    assert _key(r, "AAAUSDT", 2)["book_updates"] == 30               # equal trades and volume: more book updates
    assert _key(r, "AAAUSDT", 3)["book_cov"] == 1.0                  # higher book_cov
    assert abs(_key(r, "AAAUSDT", 4)["obi_l1"] - 0.4) < 1e-6         # equal completeness: content order
    assert _key(r, "BBBUSDT", 5)["n_buy"] == 5                       # cross file: not the later file's stub
    assert _key(r, "BBBUSDT", 8)["n_buy"] == 5
    assert _key(r, "BBBUSDT", 6)["n_buy"] == 1                       # a later known_ts still wins over completeness
    assert _key(r, "AAAUSDT", 7)["n_buy"] == 50
    old = _old_read(lk, "flow_3s", AS_OF)
    assert _key(old, "BBBUSDT", 5)["n_buy"] == 1 and _key(old, "BBBUSDT", 8)["n_buy"] == 1   # what filename DESC returned


def test_point_in_time_candidate_set_is_known_ts_le_as_of(tmp_path):
    lk = _write(tmp_path / "lake")
    rows = _all_rows(lk.root)
    spec = lk.spec("flow_3s")
    cuts = sorted(set(rows["known_ts"].to_list()))
    probe = [cuts[0] - timedelta(milliseconds=1), cuts[0], cuts[10], cuts[len(cuts) // 2], cuts[-3], cuts[-2], cuts[-1], cuts[-1] + timedelta(days=1)]
    for as_of in probe:
        got = lk.read_asof("flow_3s", as_of)
        known = rows.filter(pl.col("known_ts") <= as_of)
        # exactly the keys with a row known at as_of, each with that key's greatest known_ts <= as_of
        assert set(zip(got["symbol"], got["event_ts"], strict=True)) == set(zip(known["symbol"], known["event_ts"], strict=True))
        if got.height:
            mx = known.group_by(PK3).agg(pl.col("known_ts").max().alias("mx"))
            assert got.join(mx, on=PK3).filter(pl.col("known_ts") != pl.col("mx")).height == 0
            assert got["known_ts"].max() <= as_of
        # the same pick as the Polars reference over the candidate rows only
        ref = pit_order.latest(known, "flow_3s", spec).select(got.columns)
        assert got.equals(ref), as_of


def test_rows_known_after_as_of_change_nothing(tmp_path):
    """No look-ahead: adding rows that become known after as_of (including better copies of tied keys) leaves the read
    at as_of byte-identical."""
    lk = _write(tmp_path / "lake")
    as_of = T0 + timedelta(minutes=5)
    before = lk.read_asof("flow_3s", as_of)
    future = [_row("AAAUSDT", 1, n_buy=99, buy_vol=50.0, lag_ms=3_600_000), _row("BBBUSDT", 5, n_buy=99, lag_ms=3_600_000),
              _row("AAAUSDT", 2, n_buy=99, lag_ms=400_000)]
    lk.write("flow_3s", _frame(future))
    assert _bytes(lk.read_asof("flow_3s", as_of)) == _bytes(before)
    assert _key(lk.read_asof("flow_3s", AS_OF), "AAAUSDT", 1)["n_buy"] == 99


# ------------------------------------------------------------------ (b) stability

def test_identical_across_threads_file_names_and_compaction(tmp_path):
    lk = _write(tmp_path / "lake")
    ref = lk.read_asof("flow_3s", AS_OF)
    for threads in (1, 4):
        lt = Lake(root=lk.root)
        lt.con.execute(f"SET threads = {threads}")
        assert _bytes(lt.read_asof("flow_3s", AS_OF)) == _bytes(ref), f"threads={threads}"
    # the same files under reversed names (the later file now sorts first)
    perm = tmp_path / "perm"
    files = repair.part_files(_day_dir(lk.root))
    _day_dir(perm).mkdir(parents=True)
    for i, f in enumerate(files):
        shutil.copy(f, _day_dir(perm) / f"part-{9000 - i}-perm{i}.parquet")
    assert _bytes(Lake(root=perm).read_asof("flow_3s", AS_OF)) == _bytes(ref)
    # one compacted file (what flow maintain does): the ties become same-file, the picks do not move
    run = repair.new_run(lk.root, "tiebreaktest")
    ln = flow.compact(lk, _day_dir(lk.root), run)
    assert ln is not None and len(repair.part_files(_day_dir(lk.root))) == 1
    for threads in (1, 4):
        lt = Lake(root=lk.root)
        lt.con.execute(f"SET threads = {threads}")
        assert _bytes(lt.read_asof("flow_3s", AS_OF)) == _bytes(ref), f"after compaction, threads={threads}"


# ------------------------------------------------------------------ every reader agrees with read_asof

def test_rollup_day_equals_rollup_of_read_asof(tmp_path):
    lk = _write(tmp_path / "lake")
    r3 = lk.read_asof("flow_3s", datetime(2026, 11, 3, tzinfo=UTC))
    n = flow.rollup_day(lk, "bybit", "linear", DAY)
    m = lk.read_asof("flow_1m", datetime(2026, 11, 3, tzinfo=UTC)).sort("symbol", "event_ts")
    ref = flow.rollup(r3).drop("_n").sort("symbol", "event_ts")
    assert n == m.height == ref.height == 6
    for c in ("n_buy", "n_sell", "book_updates"):
        assert m[c].cast(pl.Int64).to_list() == ref[c].cast(pl.Int64).to_list(), c
    for c in ("buy_vol", "open", "close", "obi_l1", "book_cov"):
        assert (m[c].cast(pl.Float64) - ref[c].cast(pl.Float64)).abs().max() < 1e-6, c
    a = m.filter(pl.col("symbol") == "AAAUSDT").row(0, named=True)
    assert a["n_buy"] == 9 + 50 + 5 * 18                              # the 9-trade copy of k=1 and the k=7 revision


def test_flowlake_snapshot_and_challenge_agree_with_read_asof(tmp_path):
    root = tmp_path / "lake"
    lk = _write(root)
    start = T0 - timedelta(minutes=1)
    ref = lk.read_asof("flow_3s", AS_OF, start=start)
    fl = FlowLake(root=root).read_asof("flow_3s", AS_OF, start=start)
    assert _bytes(fl) == _bytes(ref)
    files = sorted(p.as_posix() for p in _day_dir(root).glob("*.parquet"))
    rec = SN.read_recent(lk.con, files, "symbol, event_ts, n_buy, buy_notional, book_updates, obi_l1, known_ts", "symbol, event_ts",
                         ["AAAUSDT", "BBBUSDT"], start, AS_OF)
    for sym, g in rec.items():
        want = ref.filter(pl.col("symbol") == sym).select("event_ts", "n_buy", "buy_notional", "book_updates", "obi_l1", "known_ts")
        assert g.equals(want), sym
    d = Data(tmp_path, http=Http(get_raw=_no_network))
    d._lake = lk
    agg = d._agg3s(files, ["AAAUSDT", "BBBUSDT"], start, AS_OF).sort("symbol", "event_ts")
    want = (ref.group_by("symbol", pl.col("event_ts").dt.truncate("1m")).agg(pl.col("buy_notional").sum().alias("b"))
            .sort("symbol", "event_ts"))
    assert agg["b"].cast(pl.Float64).round(3).to_list() == want["b"].cast(pl.Float64).round(3).to_list()
    flow.rollup_day(lk, "bybit", "linear", DAY)                       # challenge's flow_1m path reads the rolled-up minutes
    f1 = d.flow_1m(["AAAUSDT"], start, AS_OF)["AAAUSDT"]
    m = lk.read_asof("flow_1m", AS_OF, symbols=["AAAUSDT"]).sort("event_ts")
    assert f1["b"].round(3).to_list() == m["buy_notional"].cast(pl.Float64).round(3).to_list()


def test_partial_columns_fall_back_to_present_columns(tmp_path):
    """A file set without some schema columns (older files, minimal fixtures) still reads: terms on absent columns are
    dropped, which cannot change the pick (absent = NULL in every row)."""
    d = tmp_path / "flow_3s" / "venue=bybit" / "category=linear" / f"date={DAY}"
    d.mkdir(parents=True)
    small = _frame([_row("AAAUSDT", 0), _row("AAAUSDT", 0, n_buy=8)]).select("symbol", "event_ts", "n_buy", "n_sell", "close", "known_ts")
    small.write_parquet(d / "part-1-x.parquet")
    lk = Lake(root=tmp_path)
    rec = SN.read_recent(lk.con, [(d / "part-1-x.parquet").as_posix()], "symbol, event_ts, n_buy, known_ts", "symbol, event_ts",
                         ["AAAUSDT"], T0 - timedelta(minutes=1), AS_OF)
    assert rec["AAAUSDT"]["n_buy"].to_list() == [8]


# ------------------------------------------------------------------ (c) the shared Python / Rust fixture

def test_golden_fixture_python_side():
    exp = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
    as_of = datetime.fromtimestamp(exp["as_of_ms"] / 1000, UTC)
    lk = Lake(root=FIX / "lake")
    b = lk.read_asof("bars", as_of).sort("symbol", "event_ts")
    ms = lambda t: int(t.timestamp() * 1000)  # noqa: E731
    flt = lambda x: None if x is None else ("NaN" if x != x else x)  # noqa: E731
    got = [{"symbol": r["symbol"], "ts": ms(r["event_ts"]), "close_ts": ms(r["close_ts"]), "known_ts": ms(r["known_ts"]), "open": r["open"],
            "high": r["high"], "low": r["low"], "close": r["close"], "volume": flt(r["volume"]), "turnover": flt(r["turnover"])}
           for r in b.iter_rows(named=True)]
    assert got == exp["bars"]
    i = lk.read_asof("instruments", as_of, filters={"category": "linear"}).sort("symbol")
    assert [{"symbol": r["symbol"], "status": r["status"], "tick_size": r["tick_size"], "known_ts": ms(r["known_ts"])}
            for r in i.iter_rows(named=True)] == exp["instruments"]
    # the rule, stated independently of the generator
    by = {(x["symbol"], (x["ts"] - exp["from_ms"]) // 3_600_000): x for x in exp["bars"]}
    assert by[("AAAUSDT", 0)]["volume"] == 50.0 and by[("AAAUSDT", 1)]["turnover"] == 3000.0
    assert by[("AAAUSDT", 2)]["volume"] == 5.0 and by[("AAAUSDT", 3)]["close"] == 103.0
    assert by[("AAAUSDT", 4)]["volume"] == 1.0 and by[("AAAUSDT", 5)]["volume"] == 7.0 and by[("AAAUSDT", 6)]["volume"] == "NaN"
    assert {x["symbol"]: (x["status"], x["tick_size"]) for x in exp["instruments"]} == {
        "AAAUSDT": ("Trading", 0.01), "BBBUSDT": ("Trading", 0.1), "CCCUSDT": ("Trading", 0.5)}
    # file order: the same two files under swapped names
    for threads in (1, 4):
        lt = Lake(root=FIX / "lake")
        lt.con.execute(f"SET threads = {threads}")
        assert _bytes(lt.read_asof("bars", as_of)) == _bytes(lk.read_asof("bars", as_of))


def test_golden_fixture_file_names_do_not_matter(tmp_path):
    exp = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
    as_of = datetime.fromtimestamp(exp["as_of_ms"] / 1000, UTC)
    for rel in ("bars/venue=bybit/price_type=last/freq=1h/year=2026", "instruments/venue=bybit"):
        (tmp_path / rel).mkdir(parents=True)
        shutil.copy(FIX / "lake" / rel / "part-1000-a.parquet", tmp_path / rel / "part-2000-a.parquet")
        shutil.copy(FIX / "lake" / rel / "part-2000-b.parquet", tmp_path / rel / "part-1000-b.parquet")
    for t in ("bars", "instruments"):
        assert _bytes(Lake(root=tmp_path).read_asof(t, as_of)) == _bytes(Lake(root=FIX / "lake").read_asof(t, as_of))


# ------------------------------------------------------------------ flow maintain run lock

def test_maintain_second_copy_exits_without_touching_the_lake(tmp_path):
    lk = _write(tmp_path / "lake")
    lock = flow.lock_path(lk)
    assert lock == tmp_path / "run" / "locks" / "flow_maintain.lock" and not str(lock).startswith(str(lk.root))
    holder = subprocess.Popen([sys.executable, "-c", (
        "import sys; from pathlib import Path; from ai_trader.core.atomic import run_lock\n"
        f"with run_lock(Path(r'{lock}')) as got:\n"
        "    print('held' if got else 'busy', flush=True); sys.stdin.readline()\n")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        before = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file())
        log = flow.maintain(lk, today=date(2026, 11, 3), min_age_min=0)
        assert len(log) == 1 and log[0].startswith("skip maintain: another run holds")
        after = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file())
        assert after == before                                           # no compaction, rollup, backup or tmp file
        assert flow.maintain(lk, dry_run=True, today=date(2026, 11, 3), min_age_min=0)[0].startswith("would compact")  # dry run: no lock
    finally:
        holder.communicate("\n", timeout=30)
    log = flow.maintain(lk, today=date(2026, 11, 3), min_age_min=0)    # the lock is released with its holder
    assert any(x.startswith("compacted") for x in log) and any(x.startswith("rolled") for x in log)
    assert not list(lk.root.rglob("*.tmp"))


# ------------------------------------------------------------------ (d) / (e) on the real lake (skipped without it)

def _real_day_files(day: str, category: str = "linear") -> list[str]:
    d = REAL / "flow_3s" / "venue=bybit" / f"category={category}" / f"date={day}"
    return sorted(p.as_posix() for p in d.glob("*.parquet")) if d.is_dir() else []


def _real_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'; SET threads = 2; SET memory_limit = '800MB'")
    return con


def _pick(con, files: list[str], syms: list[str], order: str, with_filename: bool) -> pl.DataFrame:
    spec = load().schema["tables"]["flow_3s"]
    cols = ", ".join(f'"{c["name"]}"' for c in spec["columns"] if c["name"] not in ("venue", "category"))
    fn = ", filename = true" if with_filename else ""
    sql = f"""SELECT {cols} FROM (SELECT *, row_number() OVER (PARTITION BY symbol, event_ts ORDER BY {order}) AS _rn
              FROM read_parquet({files!r}, hive_partitioning = false, union_by_name = true{fn})
              WHERE symbol IN (SELECT unnest(?))) WHERE _rn = 1 ORDER BY symbol, event_ts"""
    return pl.from_arrow(con.sql(sql, params=[syms]).to_arrow_table())


@pytest.mark.skipif(not _real_day_files("2026-12-20"), reason="no real flow_3s 2026-12-20")
def test_real_lake_untied_slices_are_byte_identical():
    """(d) outside the duplicated window the new order returns exactly the old reader's bytes."""
    con = _real_con()
    syms = ["BTCUSDT", "ETHUSDT", "TAIKOUSDT"]
    for day in ("2026-12-08", "2026-12-20", "2026-12-25"):
        files = _real_day_files(day)
        if not files:
            continue
        old = _pick(con, files, syms, "known_ts DESC, filename DESC", True)
        new = _pick(con, files, syms, pit_order.order_by("flow_3s"), False)
        assert old.height > 0 and _bytes(new) == _bytes(old), day
    lk = Lake()
    lk.con.execute("SET threads = 2; SET memory_limit = '800MB'")
    as_of = datetime(2026, 12, 28, tzinfo=UTC)
    slices = [("bars", "symbol IN ('BTCUSDT', 'ETHUSDT', 'SOLUSDT') AND freq = '1h' AND event_ts >= TIMESTAMPTZ '2026-11-01' "
                       "AND event_ts < TIMESTAMPTZ '2026-12-01'"),
              ("funding", "symbol IN ('BTCUSDT', 'ETHUSDT') AND event_ts >= TIMESTAMPTZ '2026-06-01' AND event_ts < TIMESTAMPTZ '2026-12-09'"),
              ("open_interest", "symbol = 'BTCUSDT' AND event_ts >= TIMESTAMPTZ '2026-11-01' AND event_ts < TIMESTAMPTZ '2026-12-09'"),
              ("alt_series", "event_ts >= TIMESTAMPTZ '2025-01-01' AND event_ts < TIMESTAMPTZ '2026-01-01'")]
    for table, where in slices:
        if not lk.has_data(table):
            continue
        old = _old_read(lk, table, as_of, where)
        spec = lk.spec(table)
        cols = ", ".join(f'"{c["name"]}"' for c in spec["columns"])
        pk = ", ".join(f'"{k}"' for k in spec["primary_key"])
        sql = f"""SELECT {cols} FROM (SELECT *, row_number() OVER (PARTITION BY {pk} ORDER BY {lk.asof_order(table)}) AS _rn
                  FROM read_parquet('{lk._glob(table)}', hive_partitioning = true, union_by_name = true) WHERE known_ts <= ? AND {where})
                  WHERE _rn = 1 ORDER BY {pk}"""
        new = pl.from_arrow(lk.con.sql(sql, params=[as_of]).to_arrow_table())
        assert old.height > 0 and _bytes(new) == _bytes(old), table


@pytest.mark.skipif(not _real_day_files("2026-12-14"), reason="no real flow_3s 2026-12-14")
def test_real_lake_tied_window_picks_the_most_complete_copy():
    """(e) on 12-14 (three collector copies, 11,300 ambiguous linear keys) the pick has the most trades among the copies
    at the key's max known_ts, then the most volume / book updates / book_cov, and is stable across thread counts."""
    files = _real_day_files("2026-12-14")
    syms = ["BTCUSDT", "TAIKOUSDT"]
    con = _real_con()
    cols = ", ".join(f'"{c}"' for c in ("symbol", "event_ts", "n_buy", "n_sell", "buy_vol", "sell_vol", "book_updates", "book_cov", "known_ts"))
    top = pl.from_arrow(con.sql(
        f"""SELECT {cols} FROM read_parquet({files!r}, hive_partitioning = false) WHERE symbol IN (SELECT unnest(?))
            QUALIFY known_ts = max(known_ts) OVER (PARTITION BY symbol, event_ts)""", params=[syms]).to_arrow_table())
    top = top.with_columns((pl.col("n_buy").cast(pl.Int64) + pl.col("n_sell")).alias("nt"),
                           (pl.col("buy_vol").cast(pl.Float64) + pl.col("sell_vol").cast(pl.Float64)).alias("vol"))
    tied = top.filter(pl.len().over("symbol", "event_ts") > 1)
    assert tied.height > 0
    new = _pick(con, files, syms, pit_order.order_by("flow_3s"), False)
    best = tied.sort(["nt", "vol", "book_updates", "book_cov"], descending=True, nulls_last=True).group_by("symbol", "event_ts").first()
    j = best.join(new.with_columns((pl.col("n_buy").cast(pl.Int64) + pl.col("n_sell")).alias("nt_new"),
                                   (pl.col("buy_vol").cast(pl.Float64) + pl.col("sell_vol").cast(pl.Float64)).alias("vol_new"),
                                   pl.col("book_updates").alias("bu_new"), pl.col("book_cov").alias("bc_new")).select(
                      "symbol", "event_ts", "nt_new", "vol_new", "bu_new", "bc_new"), on=["symbol", "event_ts"])
    assert j.height == best.height
    assert (j["nt_new"] == j["nt"]).all() and (j["vol_new"] == j["vol"]).all()
    assert (j["bu_new"] == j["book_updates"]).all() and (j["bc_new"] == j["book_cov"]).all()
    con4 = _real_con()
    con4.execute("SET threads = 4")
    assert _bytes(_pick(con4, files, syms, pit_order.order_by("flow_3s"), False)) == _bytes(new)
