"""OF-CHUNK (2026-12-27): the H-OF6 / H-OF7 flow_3s read chunked by UTC day and the panel streamed symbol by symbol give
the same outputs as the original single read and the full in-memory panel, point in time.

Synthetic lake (real Lake.write / Lake.read_asof on a tmp root, real schema): two linear symbols plus a spot symbol, 3 s
candles every 15 s over ~2.5 days, a gap across midnight (re-gridded across chunks), a missing day, revisions in a later
file (latest known revision wins, one revision known only after as_of is ignored), late-finalised candles (dropped by
MAX_LAG_S), candles at exactly 00:00:00 / 23:59:45, candles known after as_of, and liquidation prints forming clusters.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from ai_trader.features import flow_anomaly as fa
from ai_trader.research import forward_tests as ft
from ai_trader.storage.lake import Lake

T0 = datetime(2026, 11, 9, 18, 0, tzinfo=UTC)
AS_OF = datetime(2026, 11, 12, 3, 30, 20, tzinfo=UTC)       # not minute-aligned
SCORE_FROM = datetime(2026, 11, 11, tzinfo=UTC)             # forward start (as H-OF6: day boundary)
READ_FROM = SCORE_FROM - timedelta(days=1, hours=1)         # as Context.flow_fwd
OF7_FROM = datetime(2026, 11, 11, 6, tzinfo=UTC)


def _candles(sym: str, ts: list[datetime], rng, category: str = "linear", known_lag_s: float = 4.0, scale: float = 1.0) -> pl.DataFrame:
    n = len(ts)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 3e-4, n)))
    traded = rng.random(n) < 0.8
    b = rng.standard_cauchy(n).clip(-50, 50) ** 2 * traded * scale + traded
    sv = rng.exponential(2, n) * traded
    return pl.DataFrame({
        "venue": "bybit", "category": category, "symbol": sym, "event_ts": ts,
        "buy_vol": b.astype(np.float32), "sell_vol": sv.astype(np.float32),
        "buy_notional": (b * px).astype(np.float32), "sell_notional": (sv * px).astype(np.float32),
        "n_buy": (traded * 3).astype(np.int32), "n_sell": (traded * 2).astype(np.int32), "max_trade": b.astype(np.float32),
        "mid": np.where(rng.random(n) < 0.02, np.nan, px), "spread_bps": rng.uniform(0.5, 3, n).astype(np.float32),
        "depth_bid_25": rng.uniform(1e4, 1e5, n).astype(np.float32), "depth_ask_25": rng.uniform(1e4, 1e5, n).astype(np.float32),
        "book_cov": np.where(rng.random(n) < 0.1, 0.5, 1.0).astype(np.float32), "book_updates": np.full(n, 30, np.int32),
        "known_ts": [t + timedelta(seconds=3 + known_lag_s) for t in ts],
    }).with_columns(pl.col("mid").fill_nan(None), pl.col("event_ts", "known_ts").dt.cast_time_unit("ms"))


def _grid(a: datetime, b: datetime, step_s: int = 15) -> list[datetime]:
    return [a + timedelta(seconds=step_s * k) for k in range(int((b - a).total_seconds() // step_s))]


def _build(root, with_future: bool = True) -> Lake:
    rng = np.random.default_rng(7)
    lake = Lake(root=root)
    end = AS_OF + timedelta(hours=2)                                   # candles beyond as_of exist on disk
    a_ts = [t for t in _grid(T0, end) if t.date() != datetime(2026, 11, 10).date()]        # AAA: no 11-10 at all
    b_ts = [t for t in _grid(T0, end) if not (datetime(2026, 11, 10, 22, tzinfo=UTC) <= t < datetime(2026, 11, 11, 2, tzinfo=UTC))]
    frames = {s: _candles(s, ts, rng, scale=1 + i) for i, (s, ts) in enumerate((("AAAUSDT", a_ts), ("BBBUSDT", b_ts)))}
    spot = _candles("CCCUSDT", _grid(T0, AS_OF, 60), rng, category="spot")
    base = pl.concat([frames["AAAUSDT"], frames["BBBUSDT"], spot])
    known = base.filter(pl.col("known_ts") <= AS_OF)
    lake.write("flow_3s", known)
    if with_future:
        lake.write("flow_3s", base.filter(pl.col("known_ts") > AS_OF))
    # revisions in a later file: same keys, other values, later known_ts (around midnights, inside a day, at the edges)
    edge = [datetime(2026, 11, 11, tzinfo=UTC), datetime(2026, 11, 11, 23, 59, 45, tzinfo=UTC), datetime(2026, 11, 12, tzinfo=UTC),
            datetime(2026, 11, 10, 12, 0, 15, tzinfo=UTC), READ_FROM, datetime(2026, 11, 11, 13, 7, 30, tzinfo=UTC)]
    rev = base.filter(pl.col("event_ts").is_in(pl.Series(edge).cast(pl.Datetime("ms", "UTC")).implode()) & (pl.col("category") == "linear")).with_columns(
        (pl.col("buy_notional") * 3 + 1).alias("buy_notional"), (pl.col("mid") * 1.01).alias("mid"),
        (pl.col("known_ts") + pl.duration(seconds=20)).alias("known_ts"))
    lake.write("flow_3s", rev)
    if with_future:   # a revision known only after as_of: must not replace the row known at as_of
        lake.write("flow_3s", rev.with_columns((pl.col("buy_notional") * 100).alias("buy_notional"),
                                               pl.lit(AS_OF + timedelta(hours=1)).cast(pl.Datetime("ms", "UTC")).alias("known_ts")))
    # late-finalised candles (reconnect artefacts, known_ts > end + 63 s): extra keys at odd seconds, dropped by the rollup
    late = _candles("BBBUSDT", _grid(datetime(2026, 11, 11, 9, 0, 7, tzinfo=UTC), datetime(2026, 11, 11, 9, 30, 7, tzinfo=UTC), 30), rng,
                    known_lag_s=300)
    lake.write("flow_3s", late)
    # liquidations: bursts of >= 3 prints in a few minutes (clusters) plus scattered single prints
    rows = []
    for k, t0 in enumerate([datetime(2026, 11, 10, 3, 1, tzinfo=UTC), datetime(2026, 11, 11, 7, 12, tzinfo=UTC),
                            datetime(2026, 11, 11, 15, 40, tzinfo=UTC), datetime(2026, 11, 11, 15, 55, tzinfo=UTC),
                            datetime(2026, 11, 12, 1, 3, tzinfo=UTC)]):
        for s in ("AAAUSDT", "BBBUSDT"):
            for j in range(4 + k):
                rows.append({"venue": "bybit", "symbol": s, "event_ts": t0 + timedelta(seconds=5 * j),
                             "side": "long" if (k + j) % 3 else "short", "price": 100.0 + j, "size": 50.0 * (k + 1)})
    for m in range(0, 60 * 56, 37):
        t = T0 + timedelta(minutes=m)
        rows.append({"venue": "bybit", "symbol": "AAAUSDT" if m % 2 else "BBBUSDT", "event_ts": t, "side": "long", "price": 100.0, "size": 0.5})
    liq = pl.DataFrame(rows).with_columns(pl.col("event_ts").dt.cast_time_unit("ms"),
                                          (pl.col("event_ts") + pl.duration(seconds=1)).dt.cast_time_unit("ms").alias("known_ts"))
    lake.write("liquidations", liq.filter(pl.col("known_ts") <= AS_OF) if not with_future else liq)
    return lake


@pytest.fixture(scope="module")
def lakes(tmp_path_factory):
    r1, r2 = tmp_path_factory.mktemp("lake_full") / "lake", tmp_path_factory.mktemp("lake_known") / "lake"
    return _build(r1), _build(r2, with_future=False)


@pytest.fixture(autouse=True)
def _small_window(monkeypatch):
    monkeypatch.setattr(fa, "WINDOW", 60)
    monkeypatch.setattr(fa, "MIN_VALID", 20)
    monkeypatch.setattr(ft, "wait_for_ram", lambda *a, **k: None)     # pmap's 6 GB free-RAM wait (flow_panel reference path)


def _dump(x) -> str:
    return json.dumps(x, sort_keys=True, default=lambda v: v.isoformat() if hasattr(v, "isoformat") else float(v))


@pytest.mark.parametrize("start", [READ_FROM, None, datetime(2026, 11, 11, 23, 59, 50, tzinfo=UTC)])
@pytest.mark.parametrize("sym", ["AAAUSDT", "BBBUSDT", "CCCUSDT"])
def test_day_chunked_1m_equals_single_read(lakes, start, sym):
    lake = lakes[0]
    old = ft._flow_1m(lake, sym, AS_OF, start, chunked=False)
    new = ft._flow_1m(lake, sym, AS_OF, start, chunked=True)
    if sym == "CCCUSDT":                          # spot: filtered out by category in both
        assert old.height == 0 and new.height == 0
        return
    assert new.height > 0
    assert_frame_equal(old, new, check_exact=True)
    assert new["known_ts"].max() <= AS_OF and new["event_ts"].max() < AS_OF      # point in time
    # rows / revisions known only after as_of change nothing
    assert_frame_equal(new, ft._flow_1m(lakes[1], sym, AS_OF, start, chunked=True), check_exact=True)


@pytest.mark.parametrize("start", [READ_FROM, None])
def test_symbol_batch_day_reads_equal_single_symbol_reads(lakes, start):
    lake = lakes[0]
    many = ft._flow_1m_many(lake, ["AAAUSDT", "BBBUSDT", "CCCUSDT"], AS_OF, start, chunked=True)
    assert sorted(many) == ["AAAUSDT", "BBBUSDT"]
    for sym, got in many.items():
        assert_frame_equal(ft._flow_1m(lake, sym, AS_OF, start, chunked=False), got, check_exact=True)


def test_chunked_reads_one_day_per_call(lakes, monkeypatch):
    """[start, 11-10), [11-10, 11-11), [11-11, 11-12), [11-12, open): one read_asof per UTC day, on that day's partition."""
    calls = []
    real = Lake.read_asof

    def spy(self, table, as_of, **kw):
        calls.append((self._glob(table).split("/")[-2], kw.get("start"), kw.get("end")))
        return real(self, table, as_of, **kw)

    monkeypatch.setattr(Lake, "read_asof", spy)
    ft._flow_1m(lakes[0], "BBBUSDT", AS_OF, READ_FROM, chunked=True)
    assert [c[0] for c in calls] == [f"date=2026-11-{d:02d}" for d in (9, 10, 11, 12)]
    assert [c[1] for c in calls] == [READ_FROM, *[datetime(2026, 11, d, tzinfo=UTC) for d in (10, 11, 12)]]
    assert [c[2] for c in calls] == [datetime(2026, 11, d, tzinfo=UTC) for d in (10, 11, 12)] + [None]
    # a day without a partition directory is skipped (no rows can exist for it)
    calls.clear()
    ft._flow_1m(lakes[0], "BBBUSDT", AS_OF, datetime(2026, 11, 8, 12, tzinfo=UTC), chunked=True)
    assert calls[0][0] == "date=2026-11-09"


def test_flow_symbol_panel_identical(lakes, tmp_path):
    root = str(lakes[0].root)
    ls_ = fa.liquidation_start(lakes[0], AS_OF).isoformat()
    for sym in ("AAAUSDT", "BBBUSDT"):
        outs = []
        for chunked in (False, True):
            o = str(tmp_path / f"{sym}_{chunked}.parquet")
            ft._flow_symbol(sym, AS_OF.isoformat(), READ_FROM.isoformat(), SCORE_FROM.isoformat(), ls_, o, chunked, root)
            outs.append(pl.read_parquet(o))
        assert outs[0].height > 0 and outs[0]["liq_cluster"].sum() > 0 and outs[0]["z_imbalance"].is_not_null().sum() > 0
        assert_frame_equal(outs[0], outs[1], check_exact=True)


def test_streamed_of6_of7_equal_full_panel(lakes):
    root = str(lakes[0].root)
    panel = ft.flow_panel(AS_OF, READ_FROM, SCORE_FROM, chunked=False, root=root)
    z = panel.filter(pl.col("z_imbalance").is_finite())
    thr = z.group_by("symbol").agg(pl.col("z_imbalance").abs().quantile(0.97).alias("t")).sort("symbol")
    par = {"thr": dict(thr.iter_rows())}
    a, c = ft.of6_stat(panel, SCORE_FROM, par), ft.of7_stat(panel, OF7_FROM)
    assert a["n_events"] >= 2 and a["n"] >= 1 and np.isfinite(a["est"]) and c["n_events"] > 0
    for batch in (1, 16):                         # one symbol per read, and both symbols in one read per day
        red = ft.flow_reduce(AS_OF, READ_FROM, SCORE_FROM, par, chunked=True, root=root, batch=batch)
        assert red["symbols"] == 2
        assert _dump(a) == _dump(ft.of6_combine(red["of6"], par))      # byte-identical, including the bootstrap CI
        assert _dump(c) == _dump(ft.of7_stat(red["of7"], OF7_FROM))
    # evaluate_one / record path unchanged: the evaluator output depends only on these dicts
    assert ft.of6_combine([], par)["n"] == 0 and ft.of7_stat(pl.DataFrame(), OF7_FROM)["n"] == 0


def test_streaming_first_events_equal_read_asof_minima(lakes):
    lake = lakes[0]
    assert ft._liq_first_event(lake, AS_OF) == fa.liquidation_start(lake, AS_OF)
    for syms in (["AAAUSDT"], ["BBBUSDT"], ["AAAUSDT", "BBBUSDT"]):
        df3 = lake.read_asof("flow_3s", AS_OF, symbols=syms, filters=ft.FLOW_FILTERS, columns=["event_ts"])
        assert ft._flow_first_event(lake, syms, AS_OF) == df3["event_ts"].min()
    assert ft._flow_first_event(lake, ["CCCUSDT"], AS_OF) is None          # spot only: not linear
