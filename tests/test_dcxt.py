"""DCXT: CFD tick loader (dedupe, session gaps, bars never span a gap, real spreads), TradFi sessions, splits, short WF."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ai_trader.research import dcxt_data as D
from ai_trader.research import dcxt_eval as V
from ai_trader.research import dcxt_study as St
from ai_trader.research import dcxt_ticks as K


def _ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def _write_day(folder, day: str, rows: list[tuple[int, float, float]], age_s: float = 3600) -> None:
    p = folder / f"{day}.csv"
    with p.open("w", encoding="utf-8") as f:
        f.write("time_utc,bid,ask\n")
        for t, b, a in rows:
            s = datetime.fromtimestamp(t / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{t % 1000:03d}"
            f.write(f"{s},{b},{a}\n")
    old = time.time() - age_s
    os.utime(p, (old, old))


@pytest.fixture
def ticks(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "TICKS", tmp_path / "ticks")
    monkeypatch.setattr(K, "BARS", tmp_path / "bars")
    d = tmp_path / "ticks" / "TEST100"
    d.mkdir(parents=True)
    rows = []
    t0 = _ms(2026, 12, 14, 10, 0)
    # 3 hours of ticks every 20 s, then a 30-min gap (session break), then 2 more hours
    for k in range(3 * 180):
        rows.append((t0 + k * 20_000 + 7, 100.0 + 0.01 * (k % 5), 100.02 + 0.01 * (k % 5)))
    t1 = t0 + 3 * 3_600_000 + 30 * 60_000
    for k in range(2 * 180):
        rows.append((t1 + k * 20_000 + 3, 101.0, 101.04))
    rows += rows[:50]                                   # duplicates appended by a re-run
    rows.append((t0 + 5, 100.0, 99.0))                  # crossed quote
    _write_day(d, "20261214", rows)
    return d


def test_loader_dedupes_and_never_spans_gaps(ticks):
    m, info = K.minutes("TEST100")
    assert info["ticks"] == 900 and info["dupes"] >= 50
    m1 = K.session_minutes(m)
    assert m1["sess"].n_unique() == 2
    gap_lo, gap_hi = _ms(2026, 12, 14, 13, 0), _ms(2026, 12, 14, 13, 30)
    assert m1.filter((pl.col("ts") >= gap_lo) & (pl.col("ts") < gap_hi)).height == 0
    for k in (5, 15, 60, 240):
        b = K.aggregate(m1, k)
        assert (b["ts"] % (k * 60_000) == 0).all()
        # every kept bar lies inside one session: no bar straddles the 13:00-13:30 gap
        assert not ((b["ts"] < gap_hi) & (b["ts"] + k * 60_000 > gap_lo)).any()
    h = K.aggregate(m1, 60)
    assert h.height == 4                                # 10-13 (3 bars) + 14:00-15:00 only (13:30-14:00 is a partial hour)
    meta = K.build("TEST100")
    assert meta["bars"]["1h"] == 4 and abs(meta["spread_bp"]["median"] - 2e4 * 0.01 / 100.01) < 0.5


def test_spread_columns_are_relative_half_spreads(ticks):
    K.build("TEST100")
    b = pl.read_parquet(K.BARS / "TEST100" / "1m.parquet")
    last = b.filter(pl.col("ts") >= _ms(2026, 12, 14, 14, 0)).row(0, named=True)
    assert abs(last["hs_fill"] - 0.02 / 101.02) < 1e-9 and abs(last["spread_med_bp"] - 2e4 * 0.02 / 101.02) < 1e-6
    assert abs(last["comm6"] - 3.0 / last["close"]) < 1e-12            # contract size 1 by default
    sw = pl.read_parquet(K.BARS / "TEST100" / "swap.parquet")
    mon = sw.filter(pl.col("ts") == _ms(2026, 12, 14, 22, 0))          # Monday 17:00 ET = 22:00 UTC in December
    assert mon.height == 1 and abs(mon["rate"][0] - K.SWAP_BP_NIGHT * 1e-4) < 1e-15
    sw = K.rollovers(_ms(2026, 12, 14), _ms(2026, 12, 21))
    fri = sw.filter(pl.col("ts") == _ms(2026, 12, 18, 22, 0))          # Friday: 3 nights
    assert fri.height == 1 and abs(fri["rate"][0] - 3 * K.SWAP_BP_NIGHT * 1e-4) < 1e-15


def test_young_files_are_not_read(ticks):
    _write_day(ticks, "20261215", [(_ms(2026, 12, 15, 10, 0), 100.0, 100.02)], age_s=10)
    assert [f.stem for f in K.readable("TEST100")] == ["20261214"]
    st = K.status()["TEST100"]
    assert not st["complete"]


def test_sessions():
    # NYSE: 2026-12-14 (Mon) 09:30-16:00 ET = 14:30-21:00 UTC
    ts = np.array([_ms(2026, 12, 14, 14, 25), _ms(2026, 12, 14, 14, 30), _ms(2026, 12, 14, 20, 55), _ms(2026, 12, 14, 21, 0),
                   _ms(2026, 12, 12, 15, 0), _ms(2026, 12, 25, 15, 0)])
    assert D.in_session(ts, 300_000, "us").tolist() == [False, True, True, False, False, False]
    # CME: daily break 17:00-18:00 ET (22:00-23:00 UTC in December), Saturday closed, Sunday reopen 23:00 UTC
    ts = np.array([_ms(2026, 12, 15, 21, 55), _ms(2026, 12, 15, 22, 0), _ms(2026, 12, 15, 23, 0), _ms(2026, 12, 19, 12, 0), _ms(2026, 12, 13, 23, 0)])
    assert D.in_session(ts, 300_000, "cme").tolist() == [True, False, True, False, True]
    assert D.weekend(np.array([_ms(2026, 12, 19, 1), _ms(2026, 12, 18, 23)])).tolist() == [True, False]


def test_refuse_spy():
    with pytest.raises(ValueError):
        D.refuse_spy(["QQQUSDT", "SPYUSDT"])


def test_cfd_split_rule():
    short = St.cfd_split({"first_day": "20261001", "last_day": "20261218"})
    assert short["split"] == "late25" and short["cutoff_is_post_llm"]
    assert short["cutoff_ms"] > short["start_ms"] and short["is_days"] == int(round(0.75 * ((short["end_ms"] - short["start_ms"]) // D.DAY + 1)))
    long = St.cfd_split({"first_day": "20260101", "last_day": "20261218"})
    assert long["split"] == "cutoff" and long["cutoff_ms"] == D.CUTOFF_MS


def test_short_walk_forward_is_causal():
    sc = V.schemes_short(110, 3)
    assert {"K5", "K10", "WF-A60/20", "WF-R60/20", "WF-A90/30", "WF-R90/30"} <= set(sc)
    for name, sp in sc.items():
        for tr, te in sp:
            assert len(np.intersect1d(tr, te)) == 0
            if name.startswith("WF"):
                assert tr.max() < te.min()


def test_extract_ingest_headerless_dedupes(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "BARS", tmp_path / "bars")
    p = tmp_path / "extract.csv"
    t0 = _ms(2026, 12, 14, 10, 0)
    lines = []
    for k in range(600):
        t = t0 + k * 10_000 + 327
        s = datetime.fromtimestamp(t / 1000, UTC)
        lines.append(f"{s:%Y-%m-%d},{s:%H:%M:%S}.{t % 1000:03d},{13145 + 0.5 * (k % 3)},{13146.5 + 0.5 * (k % 3)}")
    lines = lines[:300] + lines[299:300] * 3 + lines[300:]          # adjacent duplicates
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = K.ingest_extract(p, "NAS100", batch_rows=250)
    assert meta["ticks"] == 600 and meta["dupes"] == 3 and meta["backward"] == 0
    assert abs(meta["tick"] - 0.5) < 1e-9 and meta["bars"]["1m"] == 100 and meta["first_day"] == "20261214"
    assert p.read_text(encoding="utf-8").count("\n") == 603                # the source file is never modified
