"""Offline tests for BYSTREAM (D-BYSTREAM-P): partition equality up to relabelling, guarded writes, the stream reader."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ai_trader.research.bystream import build as B
from ai_trader.research.bystream import common as C


def test_partition_sets_ignore_cluster_ids():
    a = {"X": "c1", "Y": "c1", "Z": "c2"}
    b = {"X": "c7", "Y": "c7", "Z": "c0"}
    c = {"X": "c1", "Y": "c2", "Z": "c2"}
    assert B.partition_sets(a) == B.partition_sets(b)
    assert B.partition_sets(a) != B.partition_sets(c)


def test_guard_refuses_outside_and_lake(tmp_path):
    with pytest.raises(PermissionError):
        C.guard(tmp_path / "x.json")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    assert C.guard(C.OUT / "ok.json").name == "ok.json"


def test_read_stream_open_trades(tmp_path, monkeypatch):
    p = tmp_path / "data" / "research" / "bystream" / "stream.parquet"
    p.parent.mkdir(parents=True)
    pl.DataFrame({"symbol": ["AUSDT", "BUSDT"], "side": [1, -1], "entry_ms": [0, 4 * C.H1], "exit_ms": [8 * C.H1, None],
                  "why": ["stop", "open"], "net_r": [-1.0, None], "hold_h": [8.0, None], "elapsed_h": [None, 20.0]},
                 schema_overrides={"exit_ms": pl.Int64, "net_r": pl.Float64}).write_parquet(p)
    monkeypatch.setattr(C, "STREAM", p)
    S = C.read_stream()
    assert S["exit_i"][0] == 8 * C.H1 and S["exit_i"][1] == np.iinfo(np.int64).max
    assert S["R"][0] == -1.0 and np.isnan(S["R"][1])
    assert list(S["why"]) == ["stop", "open"]


def test_segments_and_constants():
    assert C.SEGS["IS"][1] == C.SEGS["HO"][0] == C.CUT
    assert C.K_STOP == 3.96 and 72.0 in C.TS_HOURS and 1200.0 in C.TS_HOURS
    assert C.RB1_TSTOP["IS"]["winners"] == 2402 and C.RB1_TSTOP["HO"]["winners"] == 669
