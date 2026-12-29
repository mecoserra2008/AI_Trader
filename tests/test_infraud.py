"""INFRAUD (offline): log parsing, governor admission overlap, job pairing, bar comparison, silence-limit tracking."""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.infraud import common as C
from ai_trader.research.infraud import dchecks as D


def test_line_ts_and_kv_strip_ansi():
    raw = "\x1b[2m2026-12-19T09:23:11.461624Z\x1b[0m \x1b[32m INFO\x1b[0m heartbeat \x1b[3mconn\x1b[0m\x1b[2m=\x1b[0m1 stream=linear/200 SOLUSDT+17 msgs=8535"
    s = C.strip(raw)
    assert C.line_ts(s) == C.ms(2026, 12, 19, 9, 23) + 11_461
    d = C.kv(s)
    assert d["conn"] == "1" and d["msgs"] == "8535"
    assert C.heartbeat_label(s) == "linear/200 SOLUSDT+17"
    assert C.line_ts("### start 2026-12-19T09:22:10Z") is None


def test_admission_overlap_sums_only_the_previous_10_seconds():
    ts = np.array([0.0, 3.0, 9.0, 25.0, 26.0])
    mb = np.array([1000, 600, 500, 900, 100], float)
    S = D.admission_overlap(ts, mb)
    assert S.tolist() == [0, 1000, 1600, 0, 900]
    # unsorted input keeps its order
    S2 = D.admission_overlap(ts[::-1], mb[::-1])
    assert S2.tolist() == S[::-1].tolist()


def test_pair_jobs_by_gpid_fifo_and_implied_end():
    rows = [{"event": "start", "ts": 0, "name": "a", "pool": "light", "slot": 0, "mb": 300, "gpid": 7},
            {"event": "end", "ts": 5, "name": "a", "slot": 0, "gpid": 7, "rc": 0, "peak_mb": 100, "cap_mb": 300},
            {"event": "start", "ts": 10, "name": "b", "pool": "light", "slot": 1, "mb": 400},
            {"event": "end", "ts": 12, "name": "b", "slot": 1, "rc": 1, "peak_mb": 400, "cap_mb": 400},
            {"event": "start", "ts": 20, "name": "c", "pool": "light", "slot": 0, "mb": 500, "gpid": 9},
            {"event": "start", "ts": 30, "name": "d", "pool": "light", "slot": 0, "mb": 600, "gpid": 10}]
    j = {x["name"]: x for x in D.pair_jobs(rows)}
    assert j["a"]["end"] == 5 and j["a"]["rc"] == 0
    assert j["b"]["end"] == 12 and j["b"]["rc"] == 1
    assert j["c"]["end"] is None and j["c"]["end_implied"] == 30
    assert "end_implied" not in j["d"]


def test_n_topics():
    assert D.n_topics("linear/200 SOLUSDT+17") == 54
    assert D.n_topics("spot/1000 BTCUSDT+1") == 4
    assert D.n_topics(None) is None


def _hb(t: str, conn: int, label: str) -> str:
    return f"{t}  INFO heartbeat conn={conn} stream={label} msgs=10 quiet_syms=0 silent_s=0\n"


def _sil(t: str, conn: int, silent: int, msgs: int, nxt: int) -> str:
    return f"{t}  WARN stream silent: reconnecting conn={conn} url=wss://x silent_s={silent} session_msgs={msgs} next_limit_s={nxt}\n"


def test_silence_runs_tracks_the_limit_in_force(tmp_path):
    p = tmp_path / "collector_20261208.log"
    lines = ["### start 2026-12-08T10:00:00Z\n", _hb("2026-12-08T10:01:00.000Z", 0, "linear/1000 BTCUSDT+1")]
    lines += [_sil("2026-12-08T11:00:00.000Z", 0, 3000, 0, 60), _sil("2026-12-08T11:01:00.000Z", 0, 60, 0, 120),
              _sil("2026-12-08T11:03:00.000Z", 0, 120, 0, 240), _sil("2026-12-08T11:07:00.000Z", 0, 240, 0, 480),
              _sil("2026-12-08T13:00:00.000Z", 0, 480, 1_000_000, 30)]
    lines += ["### exited 0; restart in 10s\n"]
    p.write_text("".join(lines), encoding="utf-8")
    R = D.silence_runs([p])
    x = R["cells"][(0, 0)]
    assert x["label"] == "linear/1000 BTCUSDT+1" and x["max_next"] == 480 and x["silent"] == 5
    # the 3000 s sleep jump was logged at the base limit (30 s): not a line 'at >= 240'
    assert x["lines_ge_240"] == 2                     # the 240 s line (limit 240 in force) and the 480 s healthy stall
    assert x["healthy_ge_240"] == 1 and x["healthy_ge_240_silent_s"] == [480]
    assert x["secs_at_ge_240"] == 4 * 60 + (13 * 3600 - (11 * 3600 + 7 * 60))


def test_compare_bars_flags_by_tick():
    b = pl.DataFrame({"symbol": ["X", "X", "Y"], "h": [0, 3_600_000, 0], "high": [10.0, 10.0, 5.0], "low": [9.0, 9.0, 4.0],
                      "close": [9.5, 9.5, 4.5], "tick": [0.1, 0.1, 0.01]})
    tr = pl.DataFrame({"symbol": ["X", "X", "Y"], "h": [0, 3_600_000, 0], "n_active": [60, 59, 60], "trades": [5, 5, 3],
                       "H": [10.05, 10.0, 5.0], "L": [9.0, 9.0, 3.97], "C": [9.5, 9.5, 4.5]})
    j = D.compare_bars(b, tr).sort("symbol")
    assert j.height == 2                              # the 59-minute hour is dropped
    assert j["d_any"].to_list() == [False, True]      # 0.05 < 1 tick for X; 0.03 > 1 tick (0.01) for Y
    assert j["dL"].to_list() == [False, True]


def test_guard_refuses_outside_paths(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        C.guard(tmp_path / "x.json")
