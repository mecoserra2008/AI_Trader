"""DESKFIX-7 (INFRAUD D-LIV-5, D-GOV-3), offline: per-connection collector freshness and delisted-aware updater staleness
in ops.liveness; free RAM at governor admission / exit and the 10 s admission reservation."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from ai_trader.ops import liveness as L

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 29, 12, 10, tzinfo=UTC).timestamp()
COLLECTOR = ("while true; do L=logs/collector_$(date -u +%Y%m%d).log; echo \"### start $(date -u +%FT%TZ)\" >> $L; "
             "./bin/atx-collector.exe collect >> $L 2>&1; echo \"### exited $?; restart in 10s\" >> $L; sleep 10; done")
UPDATER = ("while true; do L=logs/updater_$(date -u +%Y%m%d).log; echo \"### start $(date -u +%FT%TZ)\" >> $L; "
           "./bin/atx-updater.exe update --loop >> $L 2>&1; echo \"### exited $?; restart in 10s\" >> $L; sleep 10; done")
FLOW = {"symbols": ["BTCUSDT", "SOLUSDT", "ADAUSDT"], "category": "linear", "max_silence_s": 120}
CONNS = [["BTCUSDT", "ETHUSDT"], ["SOLUSDT", "XRPUSDT"], ["ADAUSDT", "AVAXUSDT"]]
SETTINGS = {"paths": {"lake": "data/lake"}, "flow": {"flush_secs": 300},
            "live": {"symbols": ["BTCUSDT", "SOLUSDT", "ADAUSDT", "MAVIAUSDT"], "bar_freqs": ["1h", "4h"], "price_types": ["last"],
                     "funding": True, "open_interest": {"interval": "4h"}, "bar_grace_secs": 5,
                     "cursor_file": "data/state/updater_cursor.json", "instruments": True,
                     "extra": [{"kind": "ls_ratio", "period": "4h", "symbols": ["BTCUSDT"]}]}}
H = 3600_000


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Desk:
    def __init__(self, root: Path, started: float = NOW - 3 * 86400):
        self.root = root
        for d in ("scripts/ops", "logs/run", "research/ledger", "config"):
            (root / d).mkdir(parents=True, exist_ok=True)
        (root / L.DESK_START).write_text(f"start collector '{COLLECTOR}'\nstart updater '{UPDATER}'\n", encoding="utf-8")
        (root / L.LOOPS_YAML).write_text(yaml.safe_dump({"loops": {
            "collector": {"outputs": [{"path": "logs/collector_*.log", "cadence_s": 600}], "flow_fresh": FLOW},
            "updater": {"outputs": [{"path": "logs/updater_*.log", "cadence_s": 600}], "stream_staleness": {"factor": 2}}}}),
            encoding="utf-8")
        (root / "research/ledger/forward_reads.yaml").write_text("reads: []\n", encoding="utf-8")
        (root / L.SETTINGS).write_text(yaml.safe_dump(SETTINGS), encoding="utf-8")
        self.procs = {}
        for k, (name, body) in enumerate((("collector", COLLECTOR), ("updater", UPDATER))):
            pf = root / "logs/run" / f"{name}.pid"
            pf.write_text(f"{500 + k}\n")
            os.utime(pf, (started, started))
            self.procs[500 + k] = (1, body)
        self.logs(started)

    def logs(self, start: float, gap: tuple[float, float] | None = None) -> None:
        """Collector heartbeats every 60 s and updater cycles every 20 s from `start` to NOW, silent inside `gap`."""
        day = datetime.fromtimestamp(NOW, UTC).strftime("%Y%m%d")
        for name, step in (("collector", 60), ("updater", 20)):
            t, lines = start, [f"### start {iso(start)[:19]}Z"]
            while t <= NOW:
                if not (gap and gap[0] < t < gap[1]):
                    lines.append(f"{iso(t)}  INFO heartbeat line")
                t += step
            p = self.root / "logs" / f"{name}_{day}.log"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.utime(p, (NOW - 5, NOW - 5))

    def flush(self, t: float, active_end: dict[str, float], conns=CONNS) -> None:
        """One part file per connection written at `t`, 3 s candles over the 300 s before it; a symbol's candles are
        active up to active_end[symbol] (default t - 3), inactive (no trade, no book update) after it."""
        d = self.root / "data/lake/flow_3s/venue=bybit/category=linear" / f"date={datetime.fromtimestamp(t, UTC):%Y-%m-%d}"
        d.mkdir(parents=True, exist_ok=True)
        for k, syms in enumerate(conns):
            rows = {"symbol": [], "event_ts": [], "n_buy": [], "n_sell": [], "book_updates": []}
            for s in syms:
                end = active_end.get(s, t - 3)
                for c in range(100):
                    ts = t - 300 + 3 * c
                    act = ts + 3 <= end
                    rows["symbol"].append(s)
                    rows["event_ts"].append(int(ts * 1000))
                    rows["n_buy"].append(2 if act else 0)
                    rows["n_sell"].append(1 if act else 0)
                    rows["book_updates"].append(5 if act else 0)
            tb = pa.table({**rows, "event_ts": pa.array(rows["event_ts"], pa.timestamp("ms", tz="UTC")),
                           "n_buy": pa.array(rows["n_buy"], pa.int32()), "n_sell": pa.array(rows["n_sell"], pa.int32()),
                           "book_updates": pa.array(rows["book_updates"], pa.int32())})
            pq.write_table(tb, d / f"part-{int(t * 1000) + k}-{k:08x}.parquet")

    def cursors(self, streams: dict[str, float], listed=("BTCUSDT", "SOLUSDT", "ADAUSDT")) -> None:
        p = self.root / "data/state/updater_cursor.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"version": 1, "streams": {k: int(v) for k, v in streams.items()}}), encoding="utf-8")
        d = self.root / "data/lake/instruments/venue=bybit"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"category": ["linear"] * len(listed), "symbol": list(listed)}),
                       d / f"part-{int((NOW - 43200) * 1000)}-abcdef01.parquet")

    def fresh_cursors(self, **over) -> dict[str, float]:
        """Every configured stream up to date (newest complete period), with overrides (ms)."""
        streams = L.updater_streams(SETTINGS["live"], self.root)
        now_ms = NOW * 1000
        cur = {}
        for k, (_s, step, lag) in streams.items():
            cur[k] = (now_ms - now_ms % (86400_000)) - 86400_000 if lag < 0 else (now_ms // step) * step - step
        cur.update(over)
        return cur

    def run(self, procs="default") -> dict:
        return L.check(self.root, now=NOW, procs=self.procs if procs == "default" else procs)

    @staticmethod
    def get(res: dict, name: str) -> L.Status:
        return next(s for s in res["loops"] if s.name == name)


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    d = Desk(tmp_path)
    d.cursors(d.fresh_cursors())
    return d


# ------------------------------------------------------------------------------------------------ collector (D-LIV-5)
def test_healthy_collector_ok_and_digest_line(desk: Desk):
    desk.flush(NOW - 400, {})
    desk.flush(NOW - 100, {})
    res = desk.run()
    st = desk.get(res, "collector")
    assert st.state == "OK", (st.red, st.amber)
    f = st.checks["flow_fresh"]
    assert f["flush"] == pytest.approx(NOW - 100, abs=0.01)
    assert all(v["silence_s"] <= 3.01 for v in f["symbols"].values())
    assert any(x.startswith("Collector flow_3s (linear)") for x in L.digest(res))


def test_one_connection_silent_amber_then_red(desk: Desk):
    desk.flush(NOW - 100, {"SOLUSDT": NOW - 100 - 200})          # SOL's connection: 200 s without a trade or book update
    st = desk.get(desk.run(), "collector")
    assert st.state == "AMBER" and any("SOLUSDT 3m" in a for a in st.amber), st.amber
    assert st.checks["flow_fresh"]["symbols"]["BTCUSDT"]["silence_s"] < 5
    for t in (NOW - 1300, NOW - 1000, NOW - 700, NOW - 400):     # earlier flushes: SOL rows present but inactive
        desk.flush(t, {"SOLUSDT": NOW - 1500})
    desk.flush(NOW - 100, {"SOLUSDT": NOW - 1500})
    st = desk.get(desk.run(), "collector")
    assert st.state == "RED" and any("SOLUSDT" in r for r in st.red), st.red


def test_missing_connection_file_counts_as_silent(desk: Desk):
    desk.flush(NOW - 1000, {})
    desk.flush(NOW - 100, {}, conns=[CONNS[0], CONNS[2]])        # SOL's connection wrote nothing for 900 s
    st = desk.get(desk.run(), "collector")
    sol = st.checks["flow_fresh"]["symbols"]["SOLUSDT"]
    assert sol["silence_s"] == pytest.approx(903, abs=1) and st.state == "RED"


def test_every_probe_silent_is_red(desk: Desk):
    desk.flush(NOW - 100, {s: NOW - 100 - 150 for s in FLOW["symbols"]})
    st = desk.get(desk.run(), "collector")
    assert st.state == "RED" and any("every probe connection" in r for r in st.red)


def test_no_flush_red_unless_collector_just_restarted(desk: Desk, tmp_path: Path):
    desk.flush(NOW - 2000, {})
    st = desk.get(desk.run(), "collector")
    assert st.state == "RED" and any("no flow_3s flush" in r for r in st.red)
    d2 = Desk(tmp_path / "b", started=NOW - 3 * 86400)
    d2.cursors(d2.fresh_cursors())
    d2.flush(NOW - 2000, {})
    d2.logs(NOW - 200)                                            # the collector process restarted 200 s ago
    st = d2.get(d2.run(), "collector")
    assert st.state == "OK", (st.red, st.amber)


def test_sleeping_laptop_resume_is_not_a_silence(desk: Desk):
    """Asleep 12:00-12:30 (NOW + ...); the first flush after the resume holds only pre-sleep candles."""
    desk.flush(NOW - 4000, {})
    desk.flush(NOW - 60, {s: NOW - 4000 for s in FLOW["symbols"]})
    desk.logs(NOW - 3 * 86400, gap=(NOW - 4000, NOW - 90))
    st = desk.get(desk.run(), "collector")
    f = st.checks["flow_fresh"]
    assert f["resume"] == pytest.approx(NOW - 60, abs=61)
    assert st.state == "OK", (st.red, st.amber)
    desk.logs(NOW - 3 * 86400)                                    # same data without the log gap: a real stall
    st = desk.get(desk.run(), "collector")
    assert st.state == "RED"


def test_stopped_collector_left_to_the_pid_rule(desk: Desk):
    desk.flush(NOW - 3000, {})
    procs = {k: v for k, v in desk.procs.items() if "collector" not in v[1]}
    st = desk.get(desk.run(procs), "collector")
    assert st.state == "RED" and st.red == ["loop not running (pid 500 dead)"]
    assert st.checks["flow_fresh"]["judged_now"] is False and st.checks["flow_fresh"]["red"]


def test_check_failure_is_amber_not_a_crash(desk: Desk, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bad parquet")
    monkeypatch.setitem(L.FRESHNESS, "flow_fresh", boom)
    st = desk.get(desk.run(), "collector")
    assert st.state == "AMBER" and "flow_fresh check failed: RuntimeError" in st.amber[0]


# ------------------------------------------------------------------------------------------------ updater (D-LIV-5)
def test_delisted_symbol_ignored_and_listed(desk: Desk):
    stale = NOW * 1000 - 439 * H
    desk.cursors(desk.fresh_cursors(**{"bars/last/1h/MAVIAUSDT": stale, "bars/last/4h/MAVIAUSDT": stale}))
    res = desk.run()
    st = desk.get(res, "updater")
    u = st.checks["stream_staleness"]
    assert st.state == "OK", (st.red, st.amber)
    assert u["delisted"] == ["MAVIAUSDT"] and u["max_staleness_all"]["stream"] == "bars/last/1h/MAVIAUSDT"
    assert u["max_staleness"]["stream"] != "bars/last/1h/MAVIAUSDT"
    line = next(x for x in L.digest(res) if x.startswith("Updater streams"))
    assert "MAVIAUSDT" in line and "user decision" in line


def test_listed_stale_stream_amber_three_symbols_red(desk: Desk):
    old = NOW * 1000 - 5 * H                                      # 1h bars: due cursor + 2 h + 5 s, overdue ~3 h > 2 x 1 h
    desk.cursors(desk.fresh_cursors(**{"bars/last/1h/SOLUSDT": old}))
    st = desk.get(desk.run(), "updater")
    assert st.state == "AMBER" and "bars/last/1h/SOLUSDT" in st.amber[0]
    desk.cursors(desk.fresh_cursors(**{f"bars/last/1h/{s}": old for s in ("BTCUSDT", "SOLUSDT", "ADAUSDT")}))
    st = desk.get(desk.run(), "updater")
    assert st.state == "RED"


def test_one_period_late_is_not_stale(desk: Desk):
    desk.cursors(desk.fresh_cursors(**{"bars/last/1h/SOLUSDT": NOW * 1000 - 3.5 * H}))    # overdue 1.5 h < 2 h
    assert desk.get(desk.run(), "updater").state == "OK"


def test_updater_resume_from_sleep_not_stale(desk: Desk):
    old = NOW * 1000 - 6 * H
    desk.cursors(desk.fresh_cursors(**{f"bars/last/1h/{s}": old for s in ("BTCUSDT", "SOLUSDT", "ADAUSDT")}))
    desk.logs(NOW - 3 * 86400, gap=(NOW - 5 * 3600, NOW - 60))
    st = desk.get(desk.run(), "updater")
    assert st.state == "OK" and st.checks["stream_staleness"]["resume"] is not None


def test_missing_cursor_file_amber(desk: Desk):
    (desk.root / "data/state/updater_cursor.json").unlink()
    st = desk.get(desk.run(), "updater")
    assert st.state == "AMBER" and "cursor file" in st.amber[0]


def test_updater_stream_keys_match_the_rust_formats():
    live = (yaml.safe_load((ROOT / "config/settings.yaml").read_text(encoding="utf-8")) or {})["live"]
    ks = L.updater_streams(live, ROOT)
    for k in ("bars/last/1h/BTCUSDT", "bars/mark/1d/ETHUSDT", "open_interest/4h/BTCUSDT", "open_interest/1h/BTCUSDT",
              "ls_ratio/4h/SOLUSDT", "ls_ratio/1h/BTCUSDT", "bars/index/1h/XAUTUSDT", "dvol/BTC", "deribit_funding/ETH",
              "fng", "instruments", "stablecoins"):
        assert k in ks, k
    assert not any(k.startswith("funding/") for k in ks)          # timer-polled, no due time
    assert ks["bars/last/4h/BTCUSDT"][1:] == (4 * H, 4 * H + 5000)
    assert L._dur_ms("15min") == L._dur_ms("15m") == 900_000 and L._dur_ms("x") is None


def test_resume_detection():
    assert L.last_resume([0, 60, 120, 600, 660]) == 600
    assert L.last_resume([0, 60, 120]) is None
    assert L.last_resume([0, 300, 360, 900, 960]) == 900            # the newest gap


def test_real_loops_yaml_enables_both_checks():
    ov = L.load_overrides(ROOT)
    assert ov["collector"]["flow_fresh"]["symbols"] == ["BTCUSDT", "SOLUSDT", "ADAUSDT"]
    assert ov["collector"]["flow_fresh"]["max_silence_s"] == 120
    assert ov["updater"]["stream_staleness"]["factor"] == 2


def test_loops_without_freshness_keys_unchanged(tmp_path: Path):
    d = Desk(tmp_path)
    (tmp_path / L.LOOPS_YAML).write_text(yaml.safe_dump({"loops": {}}), encoding="utf-8")
    res = d.run()
    assert all(not s.checks for s in res["loops"]) and not any(x.startswith(("Collector", "Updater")) for x in L.digest(res))


# ------------------------------------------------------------------------------------------------ governor (D-GOV-3)
@pytest.fixture
def gov(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("the governor is Windows-only")
    spec = importlib.util.spec_from_file_location("governor_dfx7", ROOT / "scripts" / "ops" / "governor.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    monkeypatch.setattr(g, "RUN", tmp_path)
    monkeypatch.setattr(g, "LOG", tmp_path / "governor.jsonl")
    return g


class _Stop(Exception):
    pass


def _no_wait(*_a):
    raise _Stop


def test_reservation_blocks_a_second_job_within_10s(gov, monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(gov, "time", types.SimpleNamespace(time=lambda: t[0], sleep=_no_wait))
    monkeypatch.setattr(gov, "free_mb", lambda: gov.HEADROOM_MB + 1000)
    f1, i1, _w, free, held = gov.acquire_slot("light", 800, "a")
    assert (free, held) == (gov.HEADROOM_MB + 1000, 0)
    assert [r["mb"] for r in gov.load_reservations(t[0])] == [800]
    t[0] += 5                                     # 5 s later: 2,500 - 800 reserved - 800 < 1,500 -> waits
    with pytest.raises(_Stop):
        gov.acquire_slot("light", 800, "b")
    t[0] += 5.1                                   # the first admission is 10.1 s old: no longer reserved
    f2, i2, _w, _f, held2 = gov.acquire_slot("light", 800, "b")
    assert held2 == 0 and i2 != i1
    f1.close()
    f2.close()


def test_reservation_small_job_still_fits(gov, monkeypatch):
    monkeypatch.setattr(gov, "time", types.SimpleNamespace(time=lambda: 50.0, sleep=_no_wait))
    monkeypatch.setattr(gov, "free_mb", lambda: gov.HEADROOM_MB + 2000)
    fs = [gov.acquire_slot("light", 900, "a"), gov.acquire_slot("light", 900, "b")]
    assert fs[1][4] == 900                        # 3,500 - 900 - 900 >= 1,500: admitted, the reservation logged
    with pytest.raises(_Stop):
        gov.acquire_slot("light", 300, "c")       # 3,500 - 1,800 - 300 < 1,500
    for f in fs:
        f[0].close()


def test_unreadable_reservation_file_falls_back(gov):
    (gov.RUN / "governor_reserve.json").write_text("{not json", encoding="utf-8")
    assert gov.load_reservations(time.time()) == []
    gov.save_reservations([{"ts": 1.0, "mb": 5}, {"ts": "x"}, {"mb": 3}])
    assert gov.load_reservations(5.0) == [{"ts": 1.0, "mb": 5}] and gov.load_reservations(12.0) == []
    assert gov.load_reservations(0.5) == []       # a reservation from the future (clock step) is dropped


def test_caps_and_slots_unchanged(gov):
    assert gov.SLOTS == {"heavy": 4, "light": 8} and gov.HEADROOM_MB == 1500 and gov.RESERVE_S == 10.0


def test_end_line_carries_free_mb(gov):
    gov.EndOnce({"name": "j", "slot": 0, "gpid": 7}).end(rc=0, secs=1.0)
    r = json.loads(gov.LOG.read_text(encoding="utf-8").splitlines()[0])
    assert r["event"] == "end" and isinstance(r["free_mb"], int) and r["free_mb"] > 0


def test_real_run_logs_free_mb_at_start_and_end(gov, tmp_path):
    script = tmp_path / "g.py"
    script.write_text(
        "import argparse, importlib.util, sys\nfrom pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('g', r'{ROOT / 'scripts' / 'ops' / 'governor.py'}')\n"
        "g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)\n"
        f"g.RUN = Path(r'{tmp_path}'); g.LOG = g.RUN / 'governor.jsonl'\n"
        "a = argparse.Namespace(slots='light', mb=200, name='ok', threads=1, cmd=[sys.executable, '-c', 'pass'])\n"
        "sys.exit(g.run(a))\n", encoding="utf-8")
    exe = getattr(sys, "_base_executable", sys.executable)
    assert subprocess.run([exe, str(script)], timeout=60).returncode == 0
    recs = [json.loads(x) for x in gov.LOG.read_text(encoding="utf-8").splitlines()]
    start, end = recs[0], recs[-1]
    assert start["event"] == "start" and start["free_mb"] > 0 and start["reserved_mb"] == 0
    assert end["event"] == "end" and end["rc"] == 0 and end["free_mb"] > 0
