"""DATAOPS 2026-12-29 helpers: mstape window logic and the flow_3s archive hash / manifest (offline, synthetic)."""

import gzip
import json

import numpy as np
import polars as pl

from ai_trader.research import mstape as M


def test_union_merges_overlaps():
    lo, hi = M._union(np.array([10, 0, 30, 5]), np.array([20, 8, 40, 12]))
    assert lo.tolist() == [0, 30] and hi.tolist() == [20, 40]


def _prints(rows):
    t, px, sz, sd = zip(*rows, strict=True)
    return pl.DataFrame({"t_us": list(t), "seq": list(range(len(t))), "px": list(px), "sz": list(sz),
                         "sd": pl.Series(sd, dtype=pl.Int8), "rpi": pl.Series([0] * len(t), dtype=pl.Int8)})


def test_event_rows_long_stop():
    msj = 1_000_000
    base = msj * 1000
    pr = _prints([(base - 7_000_000, 99.0, 1.0, -1),          # before the window: ignored
                  (base + 500_000, 100.5, 1.0, 1),             # above the level
                  (base + 1_000_000, 99.9, 2.0, -1),           # first print through 100.0 -> trigger
                  (base + 1_200_000, 99.8, 1.0, -1),
                  (base + 2_500_000, 99.7, 1.0, 1)])
    ev = pl.DataFrame({"side": [1], "level": [100.0], "ms_j": [msj], "q": [250.0]})
    r = M._event_rows(ev, pr).row(0, named=True)
    assert r["found"] and r["t_trig_us"] == base + 1_000_000 and r["dt_trig_ms"] == 1000
    assert abs(r["gap_bp"] - 10.0) < 1e-9                       # 99.9 is 10 bp below 100
    assert r["px_100"] == 99.9 and r["px_300"] == 99.8 and r["px_3000"] == 99.7
    assert r["n_1000"] == 2 and abs(r["vwap_1000"] - (99.9 * 2 + 99.8) / 3) < 1e-12
    assert r["worst_3000"] == 99.7
    assert r["t_q_ms"] == 200 and abs(r["px_q"] - (99.9 * 2 + 99.8) / 3) < 1e-12   # 199.8 + 99.8 >= 250
    assert r["n_win"] == 4


def test_event_rows_not_found():
    msj = 1_000_000
    pr = _prints([(msj * 1000 + 1000, 101.0, 1.0, 1)])
    ev = pl.DataFrame({"side": [1], "level": [100.0], "ms_j": [msj], "q": [50.0]})
    r = M._event_rows(ev, pr).row(0, named=True)
    assert not r["found"] and r["t_trig_us"] == -1 and r["side_300"] == 0 and np.isnan(r["px_300"])


def test_window_prints_filters_and_parses(tmp_path):
    p = tmp_path / "X.csv.gz"
    lines = ["timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional,RPI",
             "1000.0005,X,Buy,1,10.0,PlusTick,a,0,1,10,0",
             "1001.25,X,Sell,2,9.5,MinusTick,b,0,2,19,1",
             "1005,X,Buy,1,9.0,MinusTick,c,0,1,9,0"]
    with gzip.open(p, "wt") as f:
        f.write("\n".join(lines) + "\n")
    d = M._window_prints(p, np.array([1_000_000_000]), np.array([1_002_000_000]))
    assert d["t_us"].to_list() == [1_000_000_500, 1_001_250_000]
    assert d["sd"].to_list() == [1, -1] and d["rpi"].to_list() == [0, 1]


def test_archive_copy_and_verify(tmp_path, monkeypatch):
    import importlib.util
    from datetime import date
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("archive_flow3s", Path(__file__).resolve().parents[1] / "scripts" / "ops" / "archive_flow3s.py")
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    lake, arch = tmp_path / "lake", tmp_path / "arch"
    d = lake / "venue=bybit" / "category=linear" / "date=2026-11-08"
    d.mkdir(parents=True)
    pl.DataFrame({"a": [1, 2, 3]}).write_parquet(d / "part-1.parquet")
    (lake / "venue=bybit" / "category=linear" / "date=2026-11-09").mkdir()
    for i in range(2):                                          # not compacted: skipped
        pl.DataFrame({"a": [i]}).write_parquet(lake / "venue=bybit" / "category=linear" / "date=2026-11-09" / f"p{i}.parquet")
    monkeypatch.setattr(A, "LAKE", lake)
    monkeypatch.setattr(A, "ARCH", arch)
    assert A.cmd_copy(date(2026, 11, 10), False) == 0
    man = [json.loads(x) for x in (arch / "MANIFEST.jsonl").read_text().splitlines()]
    assert len(man) == 1 and man[0]["rows"] == 3 and man[0]["sha256"] == A.sha256(d / "part-1.parquet")
    assert A.cmd_copy(date(2026, 11, 10), False) == 0          # idempotent
    assert len((arch / "MANIFEST.jsonl").read_text().splitlines()) == 1
    assert A.cmd_verify(arch) == 0
    (arch / man[0]["path"]).write_bytes(b"corrupt")
    assert A.cmd_verify(arch) == 1
