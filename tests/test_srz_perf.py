"""SRZ-PERF (2026-12-27): the hourly SRZ pass with the window cache (research.srz.lakecache, runner cache=True) writes exactly
the same files as the per-row reader (cache=False), on a synthetic lake with Lake.read_asof semantics (known_ts <= as_of,
latest revision per primary key, ORDER BY primary key), revisions known before and after as_of, a symbol with flow_1m, one
with only 1m bars (fallback) and one with no 1m data (pending); plus the biases_hourly liveness helpers."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.srz import forward as FW
from ai_trader.research.srz import runner as RN
from ai_trader.research.srz.lakecache import WindowCache

O0 = datetime(2026, 12, 8, tzinfo=UTC)
AS_OF = O0 + timedelta(hours=40, minutes=5)
PK = {"bars": ["venue", "price_type", "freq", "symbol", "event_ts"], "flow_1m": ["venue", "category", "symbol", "event_ts"]}


class _AsOfLake:
    """In-memory lake with the real reader's contract (storage.lake.Lake.read_asof)."""

    def __init__(self, tables: dict[str, pl.DataFrame]):
        self.t = tables
        self.calls = 0

    def read_asof(self, table, as_of, *, symbols=None, start=None, end=None, filters=None, columns=None):
        self.calls += 1
        df = self.t[table].filter(pl.col("known_ts") <= as_of)
        if symbols is not None:
            df = df.filter(pl.col("symbol").is_in(list(symbols)))
        if start is not None:
            df = df.filter(pl.col("event_ts") >= start)
        if end is not None:
            df = df.filter(pl.col("event_ts") < end)
        for k, v in (filters or {}).items():
            df = df.filter(pl.col(k).cast(pl.Utf8) == str(v))
        df = df.sort(PK[table] + ["known_ts", "filename"], descending=[False] * len(PK[table]) + [True, True])
        df = df.unique(PK[table], keep="first", maintain_order=True).sort(PK[table])
        return df.select(columns or [c for c in df.columns if c != "filename"])


def _lake() -> _AsOfLake:
    rng = np.random.default_rng(11)
    n = 48 * 60
    ts = [O0 + timedelta(minutes=k) for k in range(n)]
    flow, b1m, b1h = [], [], []
    for j, sym in enumerate(("AAAUSDT", "BBBUSDT", "CCCUSDT")):
        px = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.0012))
        hi, lo = px * (1 + rng.uniform(0, 0.001, n)), px * (1 - rng.uniform(0, 0.001, n))
        m = pl.DataFrame({"symbol": sym, "event_ts": ts, "open": px, "high": hi, "low": lo, "close": px, "volume": 1.0}).with_columns(
            pl.col("event_ts").dt.cast_time_unit("ms"))
        m = m.with_columns((pl.col("event_ts") + pl.duration(minutes=1)).alias("known_ts"), pl.lit("f0").alias("filename"))
        rev = m.filter(pl.int_range(pl.len()) % 37 == 0).with_columns(          # revisions: half known before AS_OF, half after
            pl.col("high") * 1.004, (pl.col("known_ts") + pl.duration(hours=pl.int_range(pl.len()) % 2 * 60 + 1)).alias("known_ts"),
            pl.lit("f1").alias("filename"))
        mm = pl.concat([m, rev])
        if j == 0:
            flow.append(mm.with_columns(pl.lit("bybit").alias("venue"), pl.lit("linear").alias("category")))
        if j == 1:
            b1m.append(mm.with_columns(pl.lit("bybit").alias("venue"), pl.lit("last").alias("price_type"), pl.lit("1m").alias("freq")))
        h = m.group_by_dynamic("event_ts", every="1h").agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
                                                          pl.col("close").last(), pl.col("volume").sum())
        h = h.with_columns(pl.lit(sym).alias("symbol"), (pl.col("event_ts") + pl.duration(hours=1, seconds=2)).alias("known_ts"),
                           pl.lit("f0").alias("filename"), pl.lit("bybit").alias("venue"), pl.lit("last").alias("price_type"),
                           pl.lit("1h").alias("freq"))
        b1h.append(h)
    bars = pl.concat([pl.concat(b1h, how="diagonal"), pl.concat(b1m, how="diagonal")], how="diagonal")
    return _AsOfLake({"bars": bars, "flow_1m": pl.concat(flow, how="diagonal")})


def _rows(lake: _AsOfLake) -> list[dict]:
    out = []
    h = lake.t["bars"].filter(pl.col("freq") == "1h")
    for sym in ("AAAUSDT", "BBBUSDT", "CCCUSDT"):
        for k in range(2, 37, 2):
            o = O0 + timedelta(hours=k)
            c = h.filter((pl.col("symbol") == sym) & (pl.col("event_ts") == o - timedelta(hours=1)))["close"][0]
            for side, lo, hi in (("above", c * 1.003, c * 1.006), ("below", c * 0.994, c * 0.997)):
                out.append({"schema": FW.SCHEMA, "row_id": f"{sym}|{o.isoformat()}|{side}|0", "symbol": sym, "origin_ts": o.isoformat(),
                            "side": side, "rank": 0, "context": {"sigma_1h": 0.004},
                            "zone": {"lo": float(lo), "hi": float(hi), "confluence": 1 + k % 3},
                            "pred": {"p_touch_4h": 0.31, "p_touch_24h": 0.62, "p_touch_vol_ref_4h": 0.27, "p_touch_vol_ref_24h": 0.58,
                                     "p_hold": 0.47, "p_null": 0.55},
                            "biases": ["H-SRZ-1", "H-SRZ-2", "H-SRZ-3", "H-SRZ-4"], "outcome": None})
    return out


def _seed(d: Path, rows: list[dict]) -> None:
    (d / "rows").mkdir(parents=True)
    by = {}
    for r in rows:
        by.setdefault(r["origin_ts"][:10], []).append(r)
    for day, rs in by.items():
        (d / "rows" / f"{day}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")


def _files(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_cached_pass_writes_identical_files_to_per_row_reads(tmp_path):
    lake = _lake()
    rows = _rows(lake)
    kw = {"emit_fn": lambda s, t: [], "log": lambda *_: None, "symbols": ["AAAUSDT"]}
    for name in ("old", "new"):
        _seed(tmp_path / name, rows)
    calls = {}
    for name, cache in (("old", False), ("new", True)):
        for as_of in (AS_OF - timedelta(hours=12), AS_OF):       # two passes: the second retries what the first left pending
            lake.calls = 0
            RN.run(as_of, out=tmp_path / name, lake=lake, cache=cache, **kw)
            calls[(name, as_of)] = lake.calls
    a, b = _files(tmp_path / "old"), _files(tmp_path / "new")
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a)
    res = [r for p in sorted((tmp_path / "new" / "rows").glob("*.jsonl")) for r in RN._read_jsonl(p)]
    hb = [r["outcome"].get("hold_break") for r in res if r.get("outcome")]
    srcs = {r["outcome"].get("hold_src") for r in res if r.get("outcome")}
    assert {"hold", "break"} & set(hb) and {"flow_1m", "bars_1m"} <= srcs                       # non-trivial: both 1m sources used
    assert any("hold_pending" in r["outcome"] for r in res if r.get("outcome") and r["symbol"] == "CCCUSDT")
    assert calls[("new", AS_OF)] <= 3 < calls[("old", AS_OF)]                                   # one wide read per table


def test_window_cache_slices_equal_narrow_reads_and_delegates_outside():
    lake = _lake()
    wc = WindowCache(lake, AS_OF, O0 + timedelta(hours=3), AS_OF, ["AAAUSDT", "BBBUSDT", "CCCUSDT"])
    rng = np.random.default_rng(3)
    q = [("bars", {"venue": "bybit", "price_type": "last", "freq": "1h"}, ["event_ts", "open", "high", "low", "close", "volume"]),
         ("flow_1m", {"venue": "bybit", "category": "linear"}, ["event_ts", "high", "low"]),
         ("bars", {"venue": "bybit", "price_type": "last", "freq": "1m"}, ["event_ts", "high", "low"])]
    for i in range(60):
        tab, fl, cols = q[i % 3]
        s = O0 + timedelta(hours=3, minutes=int(rng.integers(0, 36 * 60)))
        e = min(AS_OF, s + timedelta(minutes=int(rng.integers(1, 25 * 60))))
        sym = ["AAAUSDT", "BBBUSDT", "CCCUSDT"][i % 3]
        want = lake.read_asof(tab, AS_OF, symbols=[sym], start=s, end=e, filters=fl, columns=cols)
        got = wc.read_asof(tab, AS_OF, symbols=[sym], start=s, end=e, filters=fl, columns=cols)
        assert got.schema == want.schema and got.equals(want)
    assert wc.stats["delegated"] == 0 and wc.stats["fills"] == 3
    n = wc.stats["delegated"]
    wc.read_asof("bars", AS_OF - timedelta(hours=1), symbols=["AAAUSDT"], start=O0 + timedelta(hours=4), end=O0 + timedelta(hours=9),
                 filters=q[0][1], columns=q[0][2])                                                   # another as_of
    wc.read_asof("bars", AS_OF, symbols=["AAAUSDT"], start=O0, end=O0 + timedelta(hours=9), filters=q[0][1], columns=q[0][2])  # before window
    wc.read_asof("bars", AS_OF, symbols=["ZZZUSDT"], start=O0 + timedelta(hours=4), end=O0 + timedelta(hours=9), filters=q[0][1], columns=q[0][2])
    assert wc.stats["delegated"] == n + 3


def _hourly():
    p = Path(__file__).resolve().parents[1] / "scripts" / "ops" / "biases_hourly.py"
    spec = importlib.util.spec_from_file_location("biases_hourly_t", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_hourly_liveness_missed_origins_and_skip_record(tmp_path):
    H = _hourly()
    o = datetime(2026, 12, 27, 9, tzinfo=UTC)
    passes = [{"event": "pass", "origin": (o - timedelta(hours=3)).isoformat()}, {"event": "skipped", "ts": (o - timedelta(hours=1)).isoformat()}]
    assert H.missed_origins(o, passes) == [(o - timedelta(hours=2)).isoformat(), (o - timedelta(hours=1)).isoformat()]
    assert H.missed_origins(o, []) == [] and H.missed_origins(o, [{"event": "pass", "origin": (o - timedelta(hours=1)).isoformat()}]) == []
    p = tmp_path / "hp.jsonl"
    H._record({"event": "skipped", "ts": o.isoformat()}, p)
    p.write_text(p.read_text(encoding="utf-8") + "{torn\n", encoding="utf-8")
    H._record({"event": "pass", "origin": o.isoformat(), "duration_s": 120.0}, p)
    got = H._passes(p)
    assert [r["event"] for r in got] == ["skipped", "pass"]
    rec = {"event": "pass", "started": o.isoformat(), "origin": (o + timedelta(hours=1)).isoformat(), "missed_origins": [(o - timedelta(hours=2)).isoformat(), (o - timedelta(hours=1)).isoformat()], "steps": {"srz": 9.0}}
    md = H.health_md(rec, got + passes)
    assert "missed SRZ origins 2" in md and "2 skipped on the lock" in md
