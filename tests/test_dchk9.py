"""DCHK9 helpers (offline): gap and coverage arithmetic, free-disk parsing and projection, governor pairing, registry block."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import yaml

from ai_trader.research.dchk9 import disk, lq, ops

ROOT = Path(__file__).resolve().parents[1]


def test_gaps_and_coverage():
    alive = np.array([0, 1, 2, 70, 71, 200], dtype=np.int64)
    g = lq.gaps_from_alive(alive, 0, 300, min_len=60)
    assert g == [(3, 70), (72, 200), (201, 300)]
    assert lq.overlaps(g, 60, 75) and not lq.overlaps(g, 70, 72)
    assert lq.covered_share(np.sort(alive), 0, 10) == 0.3


def test_free_series_regex_and_projection():
    m = disk.FLUSH.match("2026-12-29T15:43:03.481515Z  INFO flush trade_rows=2 tob_rows=1614 mb=1.39 free_gb=32.850833408")
    assert m and float(m.group(2)) == 32.850833408
    h = disk.hourly([(datetime(2026, 12, 29, 1, 5, tzinfo=UTC), 30.0), (datetime(2026, 12, 29, 1, 55, tzinfo=UTC), 29.0)])
    assert h == [(datetime(2026, 12, 29, 1, tzinfo=UTC), 29.0)]
    p = disk.project(25.0, 1.0, datetime(2026, 12, 29, tzinfo=UTC), {date(2026, 12, 31): 2.5})
    assert p["gx_stop_20.99"] == "2026-12-31" and p["deribit_stoptail_20.0"] == "2027-01-01"


def test_governor_pairing():
    rows = [{"event": "start", "name": "a", "slot": 1}, {"event": "start", "name": "b", "slot": 2},
            {"event": "end", "name": "a", "slot": 1, "rc": 0}, {"event": "start", "name": "a", "slot": 1}]
    pairs, un = ops._pair(rows)
    assert len(pairs) == 1 and {r["name"] for r in un} == {"a", "b"}


def test_reads_lake_static():
    assert ops.reads_lake([".venv/Scripts/python.exe", "-m", "ai_trader.research.optms.f6", "collect"]) in (True, False)
    assert ops.reads_lake(["echo"]) is None


def test_liveness_kinds_on_bodies():
    from ai_trader.ops import liveness as lv

    ds = ("start gx_rec 'G=data/x; while true; do sleep 1; done'\n"
          "start st 'while [ $(date -u +%s) -lt 1804204800 ]; do now=$(date -u +%s); next=$(( (now/86400)*86400 + 16800 )); done'\n"
          "start wk 'while true; do now=$(date -u +%s); d=1; next=$(( (now/86400 + d)*86400 + 75600 )); done'\n")
    k = {n: lp.kind for n, lp in lv.parse_desk_start(ds).items()}
    assert k == {"gx_rec": "service", "st": "bounded", "wk": "restart"}
    assert not lv._PASS.match("### 2026-12-29T10:00:00Z free disk 20 GB < 22: not starting")
    # fixed after DCHK-9 (D-LIV-1 / 4): '### arm <ts>' is now a pass line and the gx line a disk stop (AMBER)
    assert lv._PASS.match("### arm 2026-12-18T21:00:30Z")
    assert lv._DISK.match("### 2026-12-29T10:00:00Z free disk 20 GB < 22: not starting")


def test_registration_block():
    p = ROOT / "research" / "hypotheses_pending" / "DCHK9.yaml"
    d = yaml.safe_load("hypotheses:\n" + p.read_text(encoding="utf-8"))["hypotheses"]
    assert len(d) == 14 and all(v["family"] == "DESKAUD" and v["tier3a_eligible"] is False for v in d.values())
    from ai_trader.research import ledger

    assert ledger.detect_forward_candidates(d) == {}
