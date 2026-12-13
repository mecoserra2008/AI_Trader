"""WKMMQ: recorder helpers, data driver, evaluation statistics and (when built) the at-wkmmq engine end to end."""

from __future__ import annotations

import json
import subprocess
import zipfile
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research import wkmmq_data as qd
from ai_trader.research import wkmmq_eval as qe
from ai_trader.research import wkmmq_rec as rec


def test_recorder_subset_and_stop_time():
    assert len(rec.SUBSET) == 16
    assert not any("SPY" in s for s in rec.SUBSET)
    assert rec.refuse_spy(["SPYUSDT", "XAUUSDT", "spxlusdt"]) == ["XAUUSDT", "spxlusdt"]
    t = rec.next_sunday_2230(datetime(2026, 12, 12, 18, 45, tzinfo=UTC))
    assert t == datetime(2026, 12, 13, 22, 30, tzinfo=UTC)
    t2 = rec.next_sunday_2230(datetime(2026, 12, 13, 23, 0, tzinfo=UTC))
    assert t2 == datetime(2026, 12, 20, 22, 30, tzinfo=UTC)


def test_book_grid_from_snapshot(tmp_path):
    msg = {"type": "snapshot", "ts": 1, "data": {"b": [["100.25", "0.004"], ["100.20", "1.5"]], "a": [["100.30", "0.12"], ["100.45", "2"]]}}
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x.data", json.dumps(msg) + "\n")
    g = qd.book_grid([p])
    assert g["tick_size"] == pytest.approx(0.01)
    assert g["qty_step"] == pytest.approx(0.001)
    assert g["min_gap"] == pytest.approx(0.05)


def test_strategy_and_fill_sets():
    names = [s["name"] for s in qd.strategies(4.0, 3.0)]
    assert names == ["D", "DH", "DM", "G", "TJ", "TJH", "TJM"]
    d = qd.strategies(4.0, 3.0)[0]
    assert (d["k_bid"], d["k_ask"], d["kind"]) == (4.0, 3.0, "mm")
    assert qd.FILLS[0] == {"name": "Q", "model": "queue", "cancel": "prorata", "latency_ms": 100}


def test_paired_and_bootstrap():
    a = pd.DataFrame({"fri": [date(2026, 8, 7)] * 2 + [date(2026, 8, 14)] * 2, "symbol": ["A", "B"] * 2, "net": [1.0, 2.0, 3.0, 4.0]})
    b = a.assign(net=a.net - 0.5)
    s = qe.paired(a, b)
    assert np.allclose(s.values, [0.5, 0.5])
    rng = np.random.default_rng(0)
    fa = pd.DataFrame({"fri": np.repeat(np.arange(10), 50), "mk15": rng.normal(-2, 1, 500)})
    fb = pd.DataFrame({"fri": np.repeat(np.arange(10), 50), "mk15": rng.normal(1, 1, 500)})
    r = qe.boot_diff(fa, fb, n=300)
    assert r["diff"] < -2.5 and r["p_lower"] < 0.01


@pytest.mark.skipif(not qd.BIN.is_file(), reason="atx-wkmmq not built")
def test_engine_queue_vs_through(tmp_path):
    book = tmp_path / "b.jsonl"
    book.write_text(
        '{"type":"snapshot","cts":1000,"data":{"b":[["99.99","0.05"],["99.98","0.10"]],"a":[["100.01","0.05"]]}}\n'
        '{"type":"delta","cts":70001,"data":{"b":[["99.99","0.02"]],"a":[]}}\n'
        '{"type":"delta","cts":80001,"data":{"b":[["99.99","0.00"]],"a":[]}}\n', encoding="utf-8")
    tr = tmp_path / "t.csv"
    tr.write_text("timestamp,side,size,price,RPI\n70.0,Sell,0.03,99.99,0\n80.0,Sell,0.03,99.99,0\n", encoding="utf-8")
    spec = {"symbol": "TESTUSDT", "tick_size": 0.01, "qty_step": 0.01, "quote_tick": 0.01, "lot_qty": 0.01, "start_ms": 0,
            "end_ms": 600_000, "book_files": [str(book)], "trades_file": str(tr), "sigma": 0.0005, "tail_ms": 0,
            "strategies": [{"name": "TJ", "kind": "touch"}],
            "fills": [{"name": "Q", "model": "queue"}, {"name": "TT", "model": "through"}]}
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec), encoding="utf-8")
    subprocess.run([str(qd.BIN), "--spec", str(sp), "--out", str(tmp_path / "o")], check=True, capture_output=True)
    s = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    q = {x["fill"]: x for x in s["quoters"]}
    assert q["Q"]["buys"] == 1 and q["Q"]["funnel"]["fills_queue"] == 1
    assert q["TT"]["fills"] == 0


def test_jobs_subset():
    if not (qd.ws.OUT / "replay.parquet").is_file():
        pytest.skip("no WKMM replay")
    j = qd.jobs()
    assert len(j) == 507
    assert {s for s, _ in j} == set(rec.SUBSET)
    assert sum(qd.ws.segment(f) == "llm_in_sample" for _, f in j) == 139
