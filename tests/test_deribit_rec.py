"""Point-in-time reader for the Deribit options recorder (ai_trader.research.deribit_rec)."""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_trader.research import deribit_rec as dr


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def _write(root, dataset: str, day: str, name: str, cols: dict) -> None:
    d = root / dataset / day
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), d / name)


def _fixture(root):
    ts = pa.timestamp("ms", tz="UTC")
    _write(
        root, "trades", "2026-12-25", "BTC_13.parquet",
        {
            "event_ts": pa.array([_ts("2026-12-25T13:00:01"), _ts("2026-12-25T13:00:02"), _ts("2026-12-25T13:30:00"), _ts("2026-12-25T13:00:02")], ts),
            # row 2 was received late (backfill at 13:40); row 4 duplicates trade 2 (known later)
            "recv_ts": pa.array([_ts("2026-12-25T13:00:01.050"), _ts("2026-12-25T13:00:01.900"), _ts("2026-12-25T13:40:00"), _ts("2026-12-25T13:05:00")], ts),
            "trade_id": ["1", "2", "3", "2"],
            "price": [0.1, 0.2, 0.3, 0.2],
            "source": ["ws", "ws", "rest", "rest"],
        },
    )
    # a file moved aside after a schema change: union by name, extra column
    _write(
        root, "trades", "2026-12-25", "BTC_12.pre1.parquet",
        {"event_ts": pa.array([_ts("2026-12-25T12:59:00")], ts), "recv_ts": pa.array([_ts("2026-12-25T12:59:00.1")], ts), "trade_id": ["0"], "price": [0.05], "source": ["ws"], "old": [1]},
    )
    _write(root, "trades", "2026-12-25", "ETH_13.parquet", {"event_ts": pa.array([_ts("2026-12-25T13:00:01")], ts), "recv_ts": pa.array([_ts("2026-12-25T13:00:01")], ts), "trade_id": ["9"], "price": [0.01], "source": ["ws"]})
    (root / "trades" / "2026-12-25" / "BTC_14.parquet.tmp").write_bytes(b"partial")
    snaps = [_ts("2026-12-25T13:00"), _ts("2026-12-25T13:01"), _ts("2026-12-25T13:02")]
    _write(
        root, "tob", "2026-12-25", "BTC_13.parquet",
        {"snap_ts": pa.array(snaps * 2, ts), "instrument": ["A"] * 3 + ["B"] * 3, "bid_price": [0.1, 0.11, 0.12, 0.2, 0.21, 0.22]},
    )
    _write(root, "fwd", "2026-12-25", "BTC_13.parquet", {"snap_ts": pa.array(snaps, ts), "expiry_ts": pa.array([_ts("2026-12-26T08:00")] * 3, ts), "underlying_price": [49000.0, 49010.0, 49020.0]})


def test_trades_as_of_and_dedup(tmp_path):
    _fixture(tmp_path)
    a = dr.read_trades("BTC", "2026-12-25", "2026-12-26", as_of="2026-12-25T13:35:00Z", root=tmp_path)
    assert list(a["trade_id"]) == ["0", "1", "2"], "late-known backfill row excluded; duplicate dropped"
    assert a.loc[a["trade_id"] == "2", "source"].item() == "ws", "first-known copy kept"
    assert (a[["event_ts", "recv_ts"]].max(axis=1) <= _ts("2026-12-25T13:35")).all()
    b = dr.read_trades("btc", "2026-12-25", "2026-12-26", as_of="2026-12-25T14:00:00Z", root=tmp_path)
    assert list(b["trade_id"]) == ["0", "1", "2", "3"]
    # the exchange clock leads: trade 2 has recv_ts < event_ts and is known only at event_ts
    c = dr.read_trades("BTC", "2026-12-25", "2026-12-26", as_of="2026-12-25T13:00:01.950Z", root=tmp_path)
    assert list(c["trade_id"]) == ["0", "1"]
    assert dr.read_trades("ETH", "2026-12-25", "2026-12-26", as_of="2026-12-26", root=tmp_path)["trade_id"].tolist() == ["9"]


def test_tob_fwd_windows(tmp_path):
    _fixture(tmp_path)
    t = dr.read_tob("BTC", "2026-12-25T13:00", "2026-12-25T14:00", as_of="2026-12-25T13:01:30Z", root=tmp_path)
    assert len(t) == 4 and t["snap_ts"].max() == _ts("2026-12-25T13:01")
    t = dr.read_tob("BTC", "2026-12-25T13:01", "2026-12-25T13:02", as_of="2026-12-26", instruments=["B"], root=tmp_path)
    assert t["bid_price"].tolist() == [0.21]
    f = dr.read_fwd("BTC", "2026-12-25", "2026-12-26", as_of="2026-12-25T13:02:00Z", root=tmp_path)
    assert f["underlying_price"].tolist() == [49000.0, 49010.0, 49020.0]
    assert dr.read_tob("BTC", "2026-12-20", "2026-12-21", as_of="2026-12-26", root=tmp_path).empty
    assert dr.read_tob("BTC", "2026-12-25T13:00", "2026-12-25T14:00", as_of="2026-12-24", root=tmp_path).empty


def test_gaps_and_status(tmp_path):
    (tmp_path / "gaps.jsonl").write_text(
        "\n".join(json.dumps(x) for x in [{"ts": "2026-12-25T13:00:00Z", "kind": "start"}, {"ts": "2026-12-25T13:10:00Z", "kind": "down", "cur": "BTC"}]) + "\n", encoding="utf-8"
    )
    g = dr.gaps(as_of="2026-12-25T13:05:00Z", root=tmp_path)
    assert g["kind"].tolist() == ["start"]
    assert dr.status(tmp_path) == {}
