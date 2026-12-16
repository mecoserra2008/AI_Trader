"""WKMMT: tick / queue replay of WKMMR R* (driver, statistics and the atx-wkmmt engine on a synthetic weekend)."""

from __future__ import annotations

import gzip
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmmt_data as td
from ai_trader.research import wkmmt_eval as te


def test_variants_registered():
    names = [v["name"] for v in td.VARIANTS]
    assert len(names) == 12 and len(set(names)) == 12
    for v in te.PRIMARY.values():
        assert v in names
    assert {v["model"] for v in td.VARIANTS} == {"through", "touch", "queue"}
    assert {v["latency_ms"] for v in td.VARIANTS} == {250, 1000}
    assert {v["clock_ms"] for v in td.VARIANTS} == {1000, 60_000}
    assert td.R_STAR == {"d": 32.0, "l": 1, "m": 1}


def test_refuse_spy():
    with pytest.raises(AssertionError):
        td.refuse_spy(["AAPLUSDT", "SPYUSDT"])
    assert td.refuse_spy(["AAPLUSDT"]) == ["AAPLUSDT"]


def test_tape_csv_format(tmp_path):
    df = pd.DataFrame({"ts_us": [1_700_000_000_123_456, 1_700_000_001_000_000], "side": [1, -1], "qty": [0.5, 1.0],
                       "price": [100.01, 99.99], "usd": [50.0, 100.0], "rpi": [0, 1]})
    p = tmp_path / "t.csv.gz"
    assert td.tape_csv(df, p) == 2
    with gzip.open(p, "rt") as g:
        back = pd.read_csv(g)
    assert list(back.columns) == ["timestamp", "side", "size", "price", "RPI"]
    assert back.side.tolist() == ["Buy", "Sell"] and back.RPI.tolist() == [0, 1]
    assert abs(back.timestamp[0] - 1_700_000_000.123456) < 1e-6


def test_sub_book_slices_one_symbol():
    T, N = 5, 3
    a = np.arange(T * N, dtype=float).reshape(T, N) + 100
    bk = wr.Book(["A", "B", "C"], pd.date_range("2026-01-03", periods=T, freq="1min"), a, a, a, a, np.ones(N) * 1e-4,
                 np.ones(N) * 100, np.ones(N), np.ones(N) * 0.01, np.ones(N) * 1e-4, np.zeros(N), np.ones(N) * 2.75e-4,
                 ["etf", "us_stock", "fx"], d_t1=np.zeros(N), t1_idx=2)
    s = td.sub_book(bk, 1)
    assert s.syms == ["B"] and s.C.shape == (T, 1) and s.aclass == ["us_stock"]
    assert np.allclose(s.C[:, 0], a[:, 1])


def test_selection_uses_in_sample_only():
    df = pd.DataFrame({"symbol": ["A", "A", "B", "B", "C"], "segment": ["llm_in_sample", "clean_holdout"] * 2 + ["clean_holdout"],
                       "net": [0.1, -5.0, -0.1, 9.0, 3.0]})
    assert te.s2_symbols(df) == ["A"]                 # honest: in-sample only
    assert te.s2_symbols(df, None) == ["B", "C"]      # naive: full sample


def test_paired_and_verdict():
    a = pd.DataFrame({"fri": [date(2026, 8, 7)] * 2 + [date(2026, 8, 14)], "symbol": ["X", "Y", "X"], "net": [1.0, 3.0, 2.0]})
    b = pd.DataFrame({"fri": [date(2026, 8, 7)] * 2 + [date(2026, 8, 14)], "symbol": ["X", "Y", "X"], "net": [0.0, 1.0, 2.0]})
    w = te.paired(a, b)
    assert w.tolist() == [1.5, 0.0]
    assert te.verdict(True, 0.01, 10) == "supports"
    assert te.verdict(False, 0.01, 10) == "contradicts"
    assert te.verdict(True, 0.01, 5) == "inconclusive"


def _line(ts, bids, asks, u):
    f = lambda v: ",".join(f'["{p:.2f}","{q:.1f}"]' for p, q in v)
    return (f'{{"topic":"orderbook.200.TESTUSDT","type":"snapshot","ts":{ts},"cts":{ts},'
            f'"data":{{"s":"TESTUSDT","b":[{f(bids)}],"a":[{f(asks)}],"u":{u},"seq":{u}}}}}')


@pytest.mark.skipif(not td.BIN.is_file(), reason="atx-wkmmt not built")
def test_engine_touch_vs_through_vs_queue(tmp_path):
    """A print exactly at S_1: T-touch fills, T-through does not; the queue fills once 5 lots ahead have traded; the
    short is crossed at T_e by walking the asks (1 lot at 100.22, then 100.23)."""
    start = 1_700_000_040_000 - 1_700_000_040_000 % 60_000
    book, tr = tmp_path / "book.jsonl", tmp_path / "trades.csv"
    lines = [_line(start - 1000, [(100.19, 5.0)], [(100.21, 0.5)], 1),
             _line(start + 3 * 60_000 + 10_001, [(100.19, 5.0)], [(100.21, 0.2)], 2),
             _line(start + 3 * 60_000 + 20_001, [(100.19, 5.0)], [(100.22, 0.1), (100.23, 1.0)], 3),
             _line(start + 31 * 60_000, [(100.19, 5.0)], [(100.22, 0.1)], 4)]
    book.write_text("\n".join(lines) + "\n")
    tr.write_text("timestamp,side,size,price\n"
                  f"{(start + 30_000) / 1e3:.3f},Sell,0.1,100.19\n"
                  f"{(start + 3 * 60_000 + 10_000) / 1e3:.3f},Buy,0.3,100.21\n"
                  f"{(start + 3 * 60_000 + 20_000) / 1e3:.3f},Buy,0.4,100.21\n")
    spec = {"symbol": "TESTUSDT", "tick_size": 0.01, "qty_step": 0.1, "quote_tick": 0.01, "lot_qty": 0.2,
            "start_ms": start, "end_ms": start + 30 * 60_000, "book_files": [str(book)], "trades_file": str(tr),
            "p_ref": 100.0, "sigma": 0.001, "maker_fee": 0.0, "taker_fee": 2.75e-4, "depth": 50, "max_lots": 3,
            "d": 2.0, "l": 1, "m": 1, "variants": [v for v in td.VARIANTS if v["clock_ms"] == 60_000 and v["latency_ms"] == 250],
            "markouts_s": [60], "tail_ms": 0}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    r = td.run_engine(tmp_path / "spec.json", tmp_path / "out")
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    v = {q["name"]: q for q in s["variants"]}
    assert v["TT_250_1m"]["fills"] == 0
    assert v["TO_250_1m"]["sells"] == 1
    q = v["Q_250_1m"]
    # 2-lot order (lot 0.2): 3 + 4 printed lots vs 5 ahead -> 2 reach us -> filled
    assert q["sells"] == 1 and q["funnel"]["fills_queue"] == 1
    # exit walks 1 lot at 100.22 and 1 at 100.23
    assert q["exit_walk"]["levels"] == 2
    assert abs(q["exit_walk"]["vwap"] - 100.225) < 1e-9
    assert q["exit_cost"] > q["exit_cost_touch"] - 1e-12
