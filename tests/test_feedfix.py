"""FEEDFIX (2026-12-27) regression tests: atomic writes and run locks for the fpt_fwd and biases loops.

fpt_fwd failed every hour from 2026-12-11 21:20 UTC: two concurrent runs (a duplicated desk loop) wrote pred_2026-12-11.parquet
through the same `<file>.tmp`, leaving a stray trailing byte ("must end with PAR1"). biases failed every hour from
2026-12-12 21:06 UTC: three concurrent in-place rewrites of history.jsonl left an orphan fragment (JSONDecodeError "Extra data").
Offline: tmp directories only, no lake, no network.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from ai_trader.core.atomic import atomic_write_parquet, atomic_write_text, run_lock


def _no_tmp_left(d: Path) -> bool:
    return not [p for p in d.iterdir() if p.name.endswith(".tmp")]


def test_atomic_parquet_concurrent_writers_never_tear(tmp_path):
    """Many threads writing different-length frames to one target: the target always reads back whole (the old shared-tmp
    scheme could leave a torn file), and no temp file is left behind."""
    p = tmp_path / "pred_2026-12-11.parquet"
    frames = [pl.DataFrame({"origin_ts": [f"2026-12-11T{h:02d}:00:00+00:00" for h in range(n)], "x": list(range(n))})
              for n in (3, 7, 11, 19)]
    errs: list[BaseException] = []

    def w(df):
        try:
            for _ in range(15):
                atomic_write_parquet(df, p)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=w, args=(f,)) for f in frames]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    # On Windows os.replace can raise PermissionError while another thread replaces the same target; that is a failed
    # write (old or new file stays whole), never a torn one.
    assert all(isinstance(e, PermissionError) for e in errs)
    df = pl.read_parquet(p)
    assert df.height in {3, 7, 11, 19}
    assert p.read_bytes()[-4:] == b"PAR1"
    assert _no_tmp_left(tmp_path)


def test_atomic_text_replaces_whole_file(tmp_path):
    p = tmp_path / "status.json"
    atomic_write_text(p, json.dumps({"a": "x" * 5000}))
    atomic_write_text(p, json.dumps({"a": 1}))
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}
    assert _no_tmp_left(tmp_path)


def test_run_lock_is_exclusive_and_released(tmp_path):
    lk = tmp_path / ".run.lock"
    with run_lock(lk) as a:
        assert a
        with run_lock(lk) as b:
            assert not b
    with run_lock(lk) as c:
        assert c


def test_fpt_forward_skips_when_locked(tmp_path, monkeypatch):
    from ai_trader.research.fpt import forward as F

    monkeypatch.setattr(F, "out_dir", lambda: tmp_path)
    called = []
    monkeypatch.setattr(F, "_run", lambda as_of=None: called.append(1) or {"ran": True})
    with run_lock(tmp_path / ".run.lock") as got:
        assert got
        assert F.run(datetime(2026, 12, 27, tzinfo=UTC)) == {"skipped": "locked"}
    assert not called
    assert F.run(datetime(2026, 12, 27, tzinfo=UTC)) == {"ran": True}


def test_fpt_forward_names_a_torn_file(tmp_path, monkeypatch):
    """A torn pred file (the 2026-12-11 one ended b'PAR11') fails loudly with its path, and _append never overwrites it."""
    from ai_trader.research.fpt import forward as F

    monkeypatch.setattr(F, "out_dir", lambda: tmp_path)
    good = pl.DataFrame({"origin_ts": ["2026-12-10T00:00:00+00:00"], "symbol": ["BTCUSDT"], "day": ["2026-12-10"], "v": [1.0]})
    atomic_write_parquet(good, tmp_path / "pred_2026-12-10.parquet")
    torn = tmp_path / "pred_2026-12-11.parquet"
    atomic_write_parquet(good.with_columns(pl.lit("2026-12-11").alias("day")), torn)
    torn.write_bytes(torn.read_bytes() + b"1")
    before = torn.read_bytes()
    with pytest.raises(RuntimeError, match="pred_2026-12-11.parquet"):
        F._read_all("pred")
    part = good.with_columns(pl.lit("2026-12-11").alias("day"), pl.lit("2026-12-11T01:00:00+00:00").alias("origin_ts"))
    with pytest.raises(RuntimeError):
        F._append("pred", part)
    assert torn.read_bytes() == before


def test_fpt_forward_append_merges_and_dedups(tmp_path, monkeypatch):
    from ai_trader.research.fpt import forward as F

    monkeypatch.setattr(F, "out_dir", lambda: tmp_path)
    a = pl.DataFrame({"origin_ts": ["2026-12-11T00:00:00+00:00"] * 2, "symbol": ["A", "B"], "day": ["2026-12-11"] * 2, "v": [1.0, 2.0]})
    F._append("pred", a)
    b = pl.DataFrame({"origin_ts": ["2026-12-11T00:00:00+00:00", "2026-12-11T01:00:00+00:00"], "symbol": ["A", "A"],
                      "day": ["2026-12-11"] * 2, "v": [9.0, 3.0]})
    F._append("pred", b)
    out = pl.read_parquet(tmp_path / "pred_2026-12-11.parquet")
    assert out.height == 3
    assert out.filter((pl.col("symbol") == "A") & (pl.col("origin_ts") == "2026-12-11T00:00:00+00:00"))["v"].item() == 1.0  # keep first
    assert _no_tmp_left(tmp_path)


def _state(as_of: str) -> dict:
    return {"as_of": as_of, "targets": {"R-X-1": {"mu": 0.5, "p_claim": 0.7, "n_eff": 1.0}}}


def test_biases_history_skips_torn_line_and_rewrites_clean(tmp_path, monkeypatch):
    """The 2026-12-12 history.jsonl had an orphan fragment at line 2; _write must not crash on it and must rewrite whole lines."""
    from ai_trader.research import biases as B

    d = tmp_path / "data" / "research" / "biases"
    d.mkdir(parents=True)
    (tmp_path / "research" / "live").mkdir(parents=True)
    monkeypatch.setattr(B, "out_dir", lambda: d)
    monkeypatch.setattr(B, "root", lambda: tmp_path)
    monkeypatch.setattr(B, "render_md", lambda st: f"# {st['as_of']}\n")
    good = {"as_of": "2026-12-12T21:06:28+00:00", "version": B.VERSION, "t": {"R-X-1": [0.1, 0.6, 1.0]}}
    (d / "history.jsonl").write_text(json.dumps(good) + "\n" + '[0.9633, 0.9678, 2.688], "R-SIG-1": [0.85]}}\n', encoding="utf-8")
    rows, bad = B.read_history(d / "history.jsonl")
    assert len(rows) == 1 and bad == 1
    B._write(_state("2026-12-27T18:05:00+00:00"), [])
    lines = (d / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["as_of"] for x in lines] == ["2026-12-12T21:06:28+00:00", "2026-12-27T18:05:00+00:00"]
    # same as_of again replaces its row (idempotent)
    B._write(_state("2026-12-27T18:05:00+00:00"), [])
    assert len((d / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert json.loads((d / "state.json").read_text(encoding="utf-8"))["as_of"] == "2026-12-27T18:05:00+00:00"
    assert (tmp_path / "research" / "live" / "BIASES.md").read_text(encoding="utf-8").startswith("# 2026-12-27")
    assert _no_tmp_left(d)


def test_biases_write_skips_when_locked(tmp_path, monkeypatch):
    from ai_trader.research import biases as B

    d = tmp_path / "b"
    d.mkdir()
    monkeypatch.setattr(B, "out_dir", lambda: d)
    monkeypatch.setattr(B, "root", lambda: tmp_path)
    monkeypatch.setattr(B, "render_md", lambda st: "x\n")
    with run_lock(d / ".write.lock") as got:
        assert got
        B._write(_state("2026-12-27T18:05:00+00:00"), [])
    assert not (d / "history.jsonl").exists()
    assert not (d / "state.json").exists()


def test_biases_concurrent_writes_keep_history_parseable(tmp_path, monkeypatch):
    from ai_trader.research import biases as B

    d = tmp_path / "data" / "research" / "biases"
    d.mkdir(parents=True)
    (tmp_path / "research" / "live").mkdir(parents=True)
    monkeypatch.setattr(B, "out_dir", lambda: d)
    monkeypatch.setattr(B, "root", lambda: tmp_path)
    monkeypatch.setattr(B, "render_md", lambda st: "x\n")

    def w(i):
        for j in range(10):
            try:
                B._write(_state(f"2026-12-27T{i:02d}:{j:02d}:00+00:00"), [])
            except PermissionError:  # Windows replace race: a failed write, never a torn file
                pass

    ts = [threading.Thread(target=w, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    rows, bad = B.read_history(d / "history.jsonl")
    assert bad == 0 and rows
    assert os.path.getsize(d / "history.jsonl") > 0


def test_forward_tests_write_outputs_atomic(tmp_path, monkeypatch):
    """data/research/forward_tests/status.json is read hourly by the bias ledger; write_outputs replaces it whole."""
    import types

    import ai_trader.core.config as cfg
    from ai_trader.research import forward_tests as ft

    (tmp_path / "ft").mkdir()
    (tmp_path / "research" / "reports").mkdir(parents=True)
    monkeypatch.setattr(ft, "out_dir", lambda: tmp_path / "ft")
    monkeypatch.setattr(ft, "render_md", lambda st: "# status\n")
    monkeypatch.setattr(cfg, "load", lambda *a, **k: types.SimpleNamespace(root=tmp_path))
    (tmp_path / "ft" / "status.json").write_text("x" * 10000, encoding="utf-8")
    p, md = ft.write_outputs({"as_of": "2026-12-27T18:00:00+00:00", "tests": []})
    assert json.loads(p.read_text(encoding="utf-8"))["as_of"] == "2026-12-27T18:00:00+00:00"
    assert md.read_text(encoding="utf-8") == "# status\n"
    assert _no_tmp_left(tmp_path / "ft")
