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


# ------------------------------------------------------------------------------------------------ MEC-COL-STALL estimators
from ai_trader.research.infraud import premise as P  # noqa: E402
from ai_trader.research.infraud import stall as ST  # noqa: E402


def test_silent_and_pairs():
    row = np.array([[True, True, False, True, True]])
    act = np.array([[True, False, False, False, True]])
    sil = ST.silent(row, act)
    assert sil.tolist() == [[False, True, True, True, False]]
    el = np.ones_like(sil)
    assert ST.stall_pairs(sil, el).tolist() == [[False, True, True, False, False]]
    el[0, 2] = False
    assert ST.stall_pairs(sil, el).tolist() == [[False, False, False, False, False]]


def test_hourly_requires_hour_aligned_grid_and_full_eligibility():
    import pytest

    pairs = np.zeros((1, 120), bool)
    pairs[0, 70] = True
    el = np.ones((1, 120), bool)
    el[0, 5] = False
    ev, eh, hrs = ST.hourly(pairs, el, 3_600_000)
    assert ev.tolist() == [[False, True]] and eh.tolist() == [[False, True]] and hrs.tolist() == [3_600_000, 7_200_000]
    with pytest.raises(ValueError):
        ST.hourly(pairs, el, 60_000)


def test_share_cell_pass_fail_and_gate():
    rng = np.random.default_rng(0)
    n = 6000
    days = np.arange(n) // 240
    groups = days * 100 + (np.arange(n) % 25)
    hi = (rng.random(n) < 0.03).astype(float)
    lo = np.zeros(n)
    a = ST.share_cell(hi, groups, days, 1)
    b = ST.share_cell(lo, groups, days, 1)
    assert a["gate_ok"] and a["pass"] and not a["fail"] and a["p"] < 0.05 and a["p_an"] < 0.05
    assert b["gate_ok"] and b["fail"] and not b["pass"]
    small = ST.share_cell(hi[:100], groups[:100], days[:100], 1)
    assert not small["gate_ok"] and not small["pass"] and not small["fail"]


def test_cr1_share_matches_binomial_for_singleton_clusters():
    y = np.r_[np.ones(10), np.zeros(990)]
    e, u = ST.cluster_sums(y, np.arange(1000))
    r = ST.cr1_share(e, u, 0.005)
    assert abs(r["share"] - 0.01) < 1e-12 and 0.95 < r["deff"] < 1.05


def test_two_seg_and_power():
    assert ST.two_seg(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.two_seg(False, False, True, False) == ("inconclusive", "inconclusive", "inconclusive")
    assert ST.two_seg(True, False, False, True) == ("supports", "contradicts", "contradicts")
    assert ST.power(20000, 1) > ST.power(20000, 10) > ST.power(2000, 10)


def test_connections_chunk_by_25_across_categories():
    txt = ("flow:\n  symbols_per_conn: 25\n  streams:\n"
           "    - {category: linear, depth: 1000, symbols: [BTCUSDT, ETHUSDT]}\n"
           "    - {category: linear, depth: 50, symbols: [" + ", ".join(f"S{i}USDT" for i in range(30)) + "]}\n"
           "    - {category: spot, depth: 1000, symbols: [BTCUSDT, ETHUSDT]}\n")
    c = P.connections(txt)
    assert [x["label"] for x in c] == ["linear/1000 BTCUSDT+1", "linear/50 S0USDT+24", "linear/50 S25USDT+4", "spot/1000 BTCUSDT+1"]
    assert [x["conn"] for x in c] == [0, 1, 2, 3]


def test_eligibility_needs_another_active_symbol_on_the_connection():
    conns = [{"conn": 0, "stream": 0, "category": "linear", "symbols": ["A", "B"], "label": "linear/1000 A+1"},
             {"conn": 1, "stream": 1, "category": "linear", "symbols": ["C"], "label": "linear/200 C+0"}]
    act = np.array([[True, False, True], [False, False, True], [True, True, True]])
    G = {"conns": conns, "cats": {"linear": {"symbols": ["A", "B", "C"], "index": {"A": 0, "B": 1, "C": 2}}},
         "act": {"linear": act}, "live": np.array([True, True, False]), "up": {"linear": np.array([True, True, True])}}
    lv, cn = P.eligibility(G, "linear")
    assert lv.tolist() == [[True, True, False]] * 3
    assert cn[0].tolist() == [False, False, False]      # B inactive at 0, 1; minute 2 not live
    assert cn[1].tolist() == [True, False, False]
    assert cn[2].tolist() == [False, False, False]      # alone on its connection


def test_run_units_on_a_synthetic_grid():
    from ai_trader.research.infraud import run as R

    m = 180                                             # three hours from 0; split at hour 2
    row = np.ones((2, m), bool)
    act = np.ones((2, m), bool)
    act[0, 10:13] = False                               # A silent 3 minutes in hour 0 (B flows): an event
    row[0, 70] = False                                  # A: one missing row in hour 1: no event
    act[:, 130:135] = False                             # both silent in hour 2: connection not flowing -> ineligible (conn)
    conns = [{"conn": 0, "stream": 0, "category": "linear", "symbols": ["A", "B"], "label": "linear/1000 A+1"}]
    G = {"conns": conns, "cats": {"linear": {"symbols": ["A", "B"], "index": {"A": 0, "B": 1}}}, "row": {"linear": row},
         "act": {"linear": act}, "live": np.ones(m, bool), "up": {"linear": np.ones(m, bool)}, "T0": 0, "split": 2 * 3_600_000}
    u = R.units(G, "linear", ["A", "B"], "conn")
    got = {(s, int(h)): y for s, h, y in zip(u["sym"], u["hour"] // 3_600_000, u["y"], strict=True)}
    assert got == {("A", 0): 1.0, ("A", 1): 0.0, ("B", 1): 0.0}     # B hour 0 ineligible: its only peer A was silent
    v = R.units(G, "linear", ["A", "B"], "lv")
    got = {(s, int(h)): y for s, h, y in zip(v["sym"], v["hour"] // 3_600_000, v["y"], strict=True)}
    assert got[("A", 2)] == 1.0 and got[("B", 2)] == 1.0 and set(v["part"][v["hour"] >= 7_200_000]) == {"B"}
    lit = R.units(G, "linear", ["A", "B"], "conn", literal=True)
    assert lit["y"].sum() == 0
