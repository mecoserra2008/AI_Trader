"""Offline tests for ai_trader.ops.liveness (synthetic desk_start.sh, logs, pidfiles and process tables)."""
from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from ai_trader.ops import liveness as L

NOW = datetime(2026, 12, 27, 12, 10, tzinfo=UTC).timestamp()
H = 3600

HOURLY = ("while true; do now=$(date -u +%s); next=$(( now/3600*3600 + 1200 )); if [ $now -ge $next ]; then next=$(( next + 3600 )); fi; "
          "while [ $(date -u +%s) -lt $next ]; do sleep 45; done; L=logs/{n}_$(date -u +%Y%m%d).log; echo \"### $(date -u +%FT%TZ)\" >> $L; "
          "PYTHONIOENCODING=utf-8 timeout 900 .venv/Scripts/python.exe -m x.{n} run >> $L 2>&1; echo \"### exit $?\" >> $L; done")
DAILY = ("while true; do now=$(date -u +%s); next=$(( (now/86400)*86400 + 81000 )); [ $next -le $now ] && next=$(( next + 86400 )); "
         "while [ $(date -u +%s) -lt $next ]; do sleep 60; done; L=logs/{n}_$(date -u +%Y%m%d).log; echo \"### $(date -u +%FT%TZ)\" >> $L; "
         ".venv/Scripts/python.exe -m x.{n} >> $L 2>&1; echo \"### exit $?\" >> $L; done")
QUARTER = ("while true; do now=$(date -u +%s); next=$(( (now/900+1)*900 + 30 )); while [ $(date -u +%s) -lt $next ]; do sleep 20; done; "
           "echo \"### $(date -u +%FT%TZ)\" >> logs/{n}.log; uv run python scripts/{n}.py >> logs/{n}.log 2>&1; done")
RESTART = ("while true; do L=logs/{n}_$(date -u +%Y%m%d).log; echo \"### start $(date -u +%FT%TZ)\" >> $L; ./bin/{n}.exe run >> $L 2>&1; "
           "echo \"### exited $?; restart in 15s\" >> $L; sleep 15; done")
SERVICE = "uv run python scripts/{n}.py --loop >> logs/{n}.log 2>&1"
BOUNDED = "while [ $(date -u +%s) -lt 1797638400 ]; do .venv/Scripts/python.exe scripts/{n}.py >/dev/null 2>>logs/{n}.err; sleep 10; done"


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def day(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y%m%d")


class Desk:
    """A synthetic repo root: desk_start.sh, logs/run pidfiles, logs, loops.yaml, forward_reads.yaml."""

    def __init__(self, root: Path):
        self.root = root
        (root / "scripts" / "ops").mkdir(parents=True)
        (root / "logs" / "run").mkdir(parents=True)
        (root / "research" / "ledger").mkdir(parents=True)
        self.loops: dict[str, str] = {}
        self.over: dict[str, dict] = {}
        self.reads: list[dict] = []
        self.procs: dict[int, tuple[int, str]] = {}
        self._pid = 100

    def add(self, name: str, tmpl: str, *, alive: bool = True, started: float = NOW - 5 * 86400, copies: int = 1, old_body: bool = False,
            over: dict | None = None) -> str:
        body = tmpl.replace("{n}", name)
        self.loops[name] = body
        if over is not None:
            self.over[name] = over
        self._pid += 10
        pf = self.root / "logs" / "run" / f"{name}.pid"
        pf.write_text(f"{self._pid}\n")
        os.utime(pf, (started, started))
        if alive:
            self.procs[self._pid] = (1, body + (" # older" if old_body else ""))
            self.procs[self._pid + 1] = (self._pid, body)      # a subshell of the loop (same cmdline): not a copy
            for k in range(1, copies):
                self.procs[self._pid + 1 + k * 2] = (1, body)
        return body

    def log(self, rel: str, lines: list[str], mtime: float | None = None) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        if mtime is not None:
            os.utime(p, (mtime, mtime))
        return p

    def touch(self, rel: str, mtime: float) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        os.utime(p, (mtime, mtime))

    def run(self, procs="default") -> dict:
        txt = "#!/usr/bin/env bash\n" + "".join(f"start {n} '{b}'\n" for n, b in self.loops.items())
        (self.root / L.DESK_START).write_text(txt, encoding="utf-8")
        (self.root / L.LOOPS_YAML).write_text(yaml.safe_dump({"loops": self.over}), encoding="utf-8")
        (self.root / "research" / "ledger" / "forward_reads.yaml").write_text(yaml.safe_dump({"reads": self.reads}), encoding="utf-8")
        return L.check(self.root, now=NOW, procs=self.procs if procs == "default" else procs)

    @staticmethod
    def get(res: dict, name: str) -> L.Status:
        return next(s for s in res["loops"] if s.name == name)


def hourly_passes(t_last: float, n: int, codes=None, off: int = 1200) -> list[str]:
    out = []
    for k in range(n - 1, -1, -1):
        t = t_last - k * H
        out += [f"### {iso(t)}", "some output", f"### exit {(codes or {}).get(k, 0)}"]
    return out


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


# ------------------------------------------------------------------------------------------------------------ parsing
def test_parse_desk_start_kinds():
    txt = "\n".join(f"start {n} '{t.replace('{n}', n)}'" for n, t in
                    [("h", HOURLY), ("d", DAILY), ("q", QUARTER), ("r", RESTART), ("s", SERVICE), ("b", BOUNDED)])
    lp = L.parse_desk_start(txt)
    assert {k: v.kind for k, v in lp.items()} == {"h": "scheduled", "d": "scheduled", "q": "scheduled", "r": "restart", "s": "service", "b": "bounded"}
    assert (lp["h"].period_s, lp["h"].offset_s, lp["h"].log_stem, lp["h"].timeout_s) == (3600, 1200, "logs/h", 900)
    assert (lp["d"].period_s, lp["d"].offset_s) == (86400, 81000)
    assert (lp["q"].period_s, lp["q"].offset_s, lp["q"].log_fixed, lp["q"].log_stem) == (900, 30, "logs/q.log", None)
    assert lp["r"].log_stem == "logs/r" and lp["s"].log_fixed == "logs/s.log"
    assert lp["b"].until == 1797638400 and lp["b"].log_fixed == "logs/b.err"


def test_parse_log_events_and_labels():
    evs = L.parse_log(["### 2026-12-27T10:20:01Z", "noise", "### WARN biases hourly GAP: 2 origins", "### exit 0",
                       "### v1c exit 3", "### 2026-12-27T11:20:00Z retry (wanted x)", "### exited; restart in 30s",
                       "### recorder exit 1 2026-12-27T11:30:00Z", "### pass duration 170s steps {}"])
    kinds = [(e.kind, e.label, e.code, e.retry) for e in evs]
    assert kinds == [("pass", "main", None, False), ("warn", "main", None, False), ("exit", "main", 0, False), ("exit", "v1c", 3, False),
                     ("pass", "main", None, True), ("exit", "main", None, False), ("exit", "recorder", 1, False)]
    assert evs[1].ts == evs[0].ts                      # WARN without its own timestamp inherits the pass's
    assert evs[-1].ts == datetime(2026, 12, 27, 11, 30, tzinfo=UTC).timestamp()


def test_slots_between_and_active_dom():
    t0 = datetime(2026, 12, 27, 0, 0, tzinfo=UTC).timestamp()
    assert len(L.slots_between(3600, 300, t0, t0 + 86400)) == 24
    d0 = datetime(2026, 12, 1, tzinfo=UTC).timestamp()
    s = L.slots_between(86400, 5400, d0, d0 + 40 * 86400, active_dom=(1, 7))
    assert [datetime.fromtimestamp(x, UTC).day for x in s] == [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7]


# ------------------------------------------------------------------------------------------------------------ states
def test_healthy_hourly_loop_is_ok_and_maps_reads(desk: Desk):
    desk.add("fwd", HOURLY, over={"outputs": ["data/fwd/status.json"]})
    last = datetime(2026, 12, 27, 11, 20, 5, tzinfo=UTC).timestamp()
    desk.log(f"logs/fwd_{day(last)}.log", hourly_passes(last, 12))
    desk.log(f"logs/fwd_{day(last - 86400)}.log", hourly_passes(last - 12 * H, 14))
    desk.touch("data/fwd/status.json", last + 120)
    desk.reads = [{"id": "H-X-1", "feed": "loop", "loop": "fwd", "status": "running"}, {"id": "H-X-2", "feed": "loop", "loop": "fwd", "status": "read"}]
    s = Desk.get(desk.run(), "fwd")
    assert s.state == "OK", (s.red, s.amber)
    assert (s.pid_state, s.copies, s.body_current) == ("alive", 1, True)
    assert s.passes_24h == 24 and s.missed_24h == 0 and s.overdue == 0
    assert s.reads == ["H-X-1"]


def test_two_consecutive_failures_red_one_amber(desk: Desk):
    desk.add("a", HOURLY)
    desk.add("b", HOURLY)
    last = datetime(2026, 12, 27, 11, 20, 5, tzinfo=UTC).timestamp()
    desk.log(f"logs/a_{day(last)}.log", hourly_passes(last, 5, codes={0: 1, 1: 1}))
    desk.log(f"logs/b_{day(last)}.log", hourly_passes(last, 5, codes={0: 1, 2: 1}))
    res = desk.run()
    a, b = Desk.get(res, "a"), Desk.get(res, "b")
    assert a.state == "RED" and a.fail_streak["main"] == 2 and any("2 consecutive failed passes" in x for x in a.red)
    assert b.state == "AMBER" and b.fail_streak["main"] == 1


def test_labelled_exit_streak(desk: Desk):
    body = DAILY.replace('echo \\"### exit $?\\" >> $L;', 'echo \\"### exit $?\\" >> $L; x; echo \\"### v1c exit $?\\" >> $L;')
    desk.add("bk", body)
    lines = []
    for k in (2, 1, 0):
        t = datetime(2026, 12, 27 - k, 22, 30, 3, tzinfo=UTC).timestamp() - 86400
        lines += [f"### {iso(t)}", "### exit 0", f"### v1c exit {0 if k == 2 else 1}"]
    desk.log("logs/bk_20261226.log", lines)
    s = Desk.get(desk.run(), "bk")
    assert s.fail_streak == {"main": 0, "v1c": 2} and s.state == "RED"


def test_dead_pid_red_but_bounded_ended(desk: Desk):
    desk.add("svc", SERVICE, alive=False)
    desk.add("rec", BOUNDED, alive=False)
    res = desk.run()
    assert Desk.get(res, "svc").state == "RED" and "not running" in Desk.get(res, "svc").red[0]
    assert Desk.get(res, "rec").state == "ENDED"


def test_stale_pidfile_but_loop_running_is_amber(desk: Desk):
    body = desk.add("svc", SERVICE, alive=False)
    desk.procs[999] = (1, body)
    s = Desk.get(desk.run(), "svc")
    assert s.state == "AMBER" and "stale pidfile" in s.amber[0]


def test_duplicate_copies_red_and_old_body_amber(desk: Desk):
    desk.add("dup", SERVICE, copies=2)
    desk.add("old", SERVICE, old_body=True)
    res = desk.run()
    d, o = Desk.get(res, "dup"), Desk.get(res, "old")
    assert d.copies == 2 and d.state == "RED" and "copies" in d.red[0]
    assert o.body_current is False and o.state == "AMBER" and "older loop body" in o.amber[0]


def test_probe_unavailable_skips_pid_checks(desk: Desk):
    desk.add("svc", SERVICE, alive=False)
    s = Desk.get(desk.run(procs=None), "svc")
    assert s.pid_state == "unknown" and s.state == "OK"


def test_stale_output_red_young_loop_pending(desk: Desk):
    desk.add("old", DAILY, over={"outputs": ["data/old/status.json"]})
    desk.add("young", DAILY, started=NOW - 4 * H, over={"outputs": ["data/young/status.json"]})
    desk.add("never", DAILY, started=NOW - 4 * H, over={"outputs": ["data/never/*"]})
    for n in ("old", "young"):
        desk.touch(f"data/{n}/status.json", NOW - 30 * 86400)
    res = desk.run()
    old, young, never = Desk.get(res, "old"), Desk.get(res, "young"), Desk.get(res, "never")
    assert old.state == "RED" and any("output data/old/status.json 30.0d old" in x for x in old.red)
    assert young.state == "AMBER" and young.outputs[0]["state"] == "PENDING"
    assert never.state == "AMBER" and "not written yet" in " ".join(never.amber)
    assert any("no pass logged yet" in x for x in young.amber)


def test_output_glob_newest_and_cadence_override(desk: Desk):
    desk.add("g", HOURLY, over={"outputs": ["data/g/*.jsonl", {"path": "data/g/state.json", "cadence_s": 86400}]})
    desk.touch("data/g/2026-12-26.jsonl", NOW - 30 * H)
    desk.touch("data/g/2026-12-27.jsonl", NOW - 600)
    desk.touch("data/g/state.json", NOW - 20 * H)       # daily output: 20 h is fine
    last = datetime(2026, 12, 27, 11, 20, 5, tzinfo=UTC).timestamp()
    desk.log(f"logs/g_{day(last)}.log", hourly_passes(last, 24))
    s = Desk.get(desk.run(), "g")
    assert [o["state"] for o in s.outputs] == ["OK", "OK"] and s.outputs[0]["path"] == "data/g/2026-12-27.jsonl"
    assert s.state == "OK", (s.red, s.amber)


def test_warn_last_24h_red_older_ignored(desk: Desk):
    desk.add("bi", HOURLY)
    desk.add("bo", HOURLY)
    last = datetime(2026, 12, 27, 11, 20, 5, tzinfo=UTC).timestamp()
    lines = hourly_passes(last, 24)
    desk.log(f"logs/bi_{day(last)}.log", lines[:-6] + ["### WARN bi hourly OVERRUN: pass took 3300s"] + lines[-6:])
    old = last - 2 * 86400
    desk.log(f"logs/bo_{day(old)}.log", [f"### {iso(old)}", "### WARN bo hourly GAP: 3 origins", "### exit 0"])
    desk.log(f"logs/bo_{day(last)}.log", lines)
    res = desk.run()
    bi, bo = Desk.get(res, "bi"), Desk.get(res, "bo")
    assert bi.state == "RED" and len(bi.warns_24h) == 1 and "WARN" in bi.red[0]
    assert bo.warns_24h == [] and bo.state == "OK"


def test_missed_slots_amber_overdue_red(desk: Desk):
    desk.add("m", HOURLY)
    desk.add("o", HOURLY)
    last = datetime(2026, 12, 27, 11, 20, 5, tzinfo=UTC).timestamp()
    lines = []
    for k in range(23, -1, -1):
        if k in (5, 6):                                 # an overrun dropped two origins
            continue
        lines += [f"### {iso(last - k * H)}", "### exit 0"]
    desk.log(f"logs/m_{day(last)}.log", lines)
    stale = last - 5 * H
    desk.log(f"logs/o_{day(stale)}.log", [f"### {iso(stale)}", "### exit 0"])
    res = desk.run()
    m, o = Desk.get(res, "m"), Desk.get(res, "o")
    assert m.missed_24h == 2 and m.state == "AMBER"
    assert o.overdue == 5 and o.state == "RED" and "no pass for 5 slots" in " ".join(o.red)


def test_pass_running_past_cadence_amber(desk: Desk):
    desk.add("long", HOURLY)
    t = datetime(2026, 12, 27, 9, 20, 4, tzinfo=UTC).timestamp()
    desk.log(f"logs/long_{day(t)}.log", [f"### {iso(t - H)}", "### exit 0", f"### {iso(t)}", "still working"])
    s = Desk.get(desk.run(), "long")
    assert s.in_progress_s == pytest.approx(NOW - t) and any("still running" in x for x in s.amber)


def test_restart_loop_crash_loop_red(desk: Desk):
    desk.add("crash", RESTART)
    desk.add("calm", RESTART)
    t = NOW - 2 * H
    desk.log(f"logs/crash_{day(t)}.log", [f"### start {iso(t)}", "### exited 1; restart in 15s", f"### start {iso(t + 20)}",
                                          "### exited 1; restart in 15s", f"### start {iso(t + 40)}"])
    old = NOW - 3 * 86400
    desk.log(f"logs/calm_{day(old)}.log", [f"### start {iso(old)}", "### exited 1; restart in 15s", f"### start {iso(old + 20)}",
                                          "### exited 1; restart in 15s", f"### start {iso(old + 40)}"])
    res = desk.run()
    assert Desk.get(res, "crash").state == "RED" and Desk.get(res, "crash").failed_exits_24h == 2
    assert Desk.get(res, "calm").state == "OK"


def test_traceback_inferred_exits(desk: Desk):
    desk.add("q", QUARTER)
    t = datetime(2026, 12, 27, 12, 0, 30, tzinfo=UTC).timestamp()
    lines = []
    for k in range(100, -1, -1):
        lines.append(f"### {iso(t - k * 900)}")
        if k in (2, 3):
            lines += ["Traceback (most recent call last):", "ValueError: boom"]
    desk.log("logs/q.log", lines)
    s = Desk.get(desk.run(), "q")
    # passes k=3 and k=2 failed, k=1 finished clean -> streak reset; the newest (k=0, 9.5 min old) may still be running
    assert s.exit_source == "traceback" and s.fail_streak["main"] == 0 and s.state == "OK", (s.red, s.amber)
    ex = L.traceback_exits(L.parse_log(lines), NOW, 900)
    assert [e.code for e in ex][-3:] == [1, 1, 0] and len(ex) == 100
    ex2 = L.traceback_exits(L.parse_log(lines + ["Traceback (most recent call last):"]), NOW, 900)
    assert len(ex2) == 101 and ex2[-1].code == 1       # a traceback settles the newest pass at once


def test_fundx_style_active_dom_no_false_overdue(desk: Desk):
    body = DAILY.replace("+ 81000", "+ 5400")
    desk.add("fx", body, started=NOW - 2 * H, over={"active_dom": [1, 7]})
    s = Desk.get(desk.run(), "fx")
    assert s.overdue == 0 and s.state == "AMBER" and "first slot 01-01 01:30" in s.amber[0]


def test_digest_short_and_lists_red(desk: Desk):
    for i in range(40):
        desk.add(f"s{i}", SERVICE, alive=i % 3 != 0)
    res = desk.run()
    d = L.digest(res)
    assert len(d) <= 60 and "RED" in d[1] and d[d.index("## RED") + 1].startswith("- **s0**")
    assert L.to_json(res)["loops"][0]["name"] == "s0"


# ------------------------------------------------------------------------------------------------------------ real files
def test_real_desk_start_and_loops_yaml_agree():
    root = L.ROOT
    loops = L.parse_desk_start((root / L.DESK_START).read_text(encoding="utf-8"))
    assert loops and all(lp.kind in ("scheduled", "restart", "service", "bounded") for lp in loops.values())
    assert all(lp.period_s for lp in loops.values() if lp.kind == "scheduled")
    ov = L.load_overrides(root)
    assert set(ov) <= set(loops), f"loops.yaml names loops missing from desk_start.sh: {sorted(set(ov) - set(loops))}"
    feeding = {k for k, v in L.reads_by_loop(root).items() if v}
    live = {k for k in feeding if k in loops and loops[k].kind != "bounded"}
    missing = sorted(k for k in live if not (ov.get(k) or {}).get("outputs"))
    assert not missing, f"loops feeding live forward reads need an output in research/ledger/loops.yaml: {missing}"
