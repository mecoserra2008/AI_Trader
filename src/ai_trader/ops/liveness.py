"""Desk loop liveness (LIVENESS, 2026-12-27): is every scripts/ops/desk_start.sh loop alive, on schedule and advancing?

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.ops.liveness [--json] [--all] [--strict]

Read-only. It never starts, stops or signals a process and never writes data/ or the lake; the desk snapshot writes
its digest into the snapshot directory (feeds.md / feeds.json).

What it checks, per `start <name> '<body>'` line of desk_start.sh:
- the schedule, parsed from the body: `next=$(( (now/N+1)*N + off ))` / `now/N*N + off` -> slots k*N + off (scheduled);
  `while true; do L=...` without a slot -> restart loop; `while [ $(date -u +%s) -lt EPOCH ]` -> bounded (ENDED after
  EPOCH); no loop -> service. Logs: `L=logs/<stem>_$(date ...).log` (newest 3 files) or the first `>> <file>.log`.
- pid: logs/run/<name>.pid against the msys process table (Git Bash /proc, one probe of ~0.1 s), whether that process
  runs the current body (an older body = desk_start.sh changed since the loop started), and how many top-level copies
  of the body run (a duplicated loop tore two forward feeds in December: FEEDFIX).
- the log's `### <ts>` / `### start <ts>` / `### arm <ts>` pass starts and `### [label] exit N` lines: last pass,
  trailing non-zero streak per label, passes and missed slots in 24 h (in the last cadence for loops slower than a day),
  overdue slots since the last pass, a pass still running past its cadence, `### WARN` lines in the last 24 h, and
  disk-stop lines (`### [WARN ]<ts> free disk ...`: gx_rec's restart guard, ops.guarded_extract) in the last 24 h.
- slot checks run for scheduled loops, for bounded loops with a slot (until their end), and for any loop whose
  loops.yaml entry sets `slot_check: true` with `cadence_s` / `offset_s` (wkmmq_rec's weekly arm, DCHK-9 D-LIV-2 / 4).
- outputs declared in research/ledger/loops.yaml (newest mtime of a path or a one-level glob) against their cadence,
  optionally only inside a [from, until] window, and which live forward reads (research/ledger/forward_reads.yaml,
  feed: loop) each loop feeds.

- data freshness for the two always-on Rust feeds (INFRAUD D-LIV-5), enabled per loop in loops.yaml: their log mtime
  only sees the process die or hang (heartbeats keep the log fresh whatever flows).
  * collector `flow_fresh: {symbols, category, max_silence_s}`: one probe symbol per websocket connection (BTCUSDT,
    SOLUSDT, ADAUSDT). The lake is flushed every flow.flush_secs (300 s), so silence is measured at the newest flush:
    newest flush time - end of the symbol's newest active 3 s candle (trades or book updates). AMBER above
    max_silence_s (120 s); RED above 2 x flush_secs + max_silence_s or when every probe is silent; RED when there was
    no flush for 2 x flush_secs + max_silence_s.
  * updater `stream_staleness: {factor}`: per-stream overdue from the updater's cursor file, as its heartbeat's
    `max staleness` (now - (cursor + step + lag)), flagged above factor x step. Symbols missing from the newest
    instrument snapshot (delisted) are ignored and listed; removing them from live.symbols is the user's call.
    AMBER on 1-2 symbols / feeds, RED on 3 or more or on 10 % of the judged streams.
  Both judge from the later of the data, the last `### start` / pidfile start and the last resume (the first log line
  after a gap > RESUME_GAP_S: a sleeping laptop), like the output rule below; a stopped loop is left to the pid rule.

RED: pid dead (loop not ENDED), >= 2 consecutive failed passes (scheduled) or >= 2 failed exits in 24 h (restart
loop), >= 2 overdue slots, output older than 2 x cadence + lag (judged from the loop start when the loop is younger),
a `### WARN` line in the last 24 h, more than one copy of the loop. AMBER: one failure, a missed slot in 24 h, a pass
running past its cadence, an older body, a stale pidfile, a feed waiting for its first pass, a disk-stop line in 24 h
(the pass wrote nothing; a guarded pass also exits 3, so two in a row turn RED).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DESK_START = Path("scripts/ops/desk_start.sh")
LOOPS_YAML = Path("research/ledger/loops.yaml")
RUN_DIR = Path("logs/run")
GRACE_S = 180            # a pass start is echoed <= 60 s after its slot; 3 min of slack
TAIL_BYTES = 1 << 20     # read at most the last 1 MiB of each log
N_LOG_FILES = 3
DAY = 86400
SETTINGS = Path("config/settings.yaml")
DATASOURCES = Path("config/datasources.yaml")
RESUME_GAP_S = 180       # a log silent this long (collector heartbeats every 60 s, updater cycles every 20 s): suspended
FLOW_LOOKBACK_S = 1800   # flow_3s flushes searched for a symbol's newest active candle

_START = re.compile(r"^start\s+([A-Za-z0-9_]+)\s+'(.*)'\s*$", re.MULTILINE)
_SLOT = re.compile(r"next=\$\(\(\s*\(?\s*now/(\d+)(?:\+1)?\s*\)?\s*\*\s*(\d+)\s*\+\s*(\d+)\s*\)\)")
_UNTIL = re.compile(r"^while \[ \$\(date -u \+%s\) -lt (\d+) \]")
_LOGDATED = re.compile(r"L=([\w./-]+?)_\$\(date -u \+(%Y%m%d|%Y%m)\)\.log")
_LOGFIXED = re.compile(r"(?:>>|2>>)\s*([\w./-]+\.(?:log|err))")
_TIMEOUT = re.compile(r"\btimeout (\d+)\b")
_ISO = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
_PASS = re.compile(r"^### (?:start |arm )?(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|\+00:00)?(\s+retry\b.*)?\s*$")
_TB = "Traceback (most recent call last)"
# a disk stop: gx_rec's "### <ts> free disk N GB < 22: not starting", ops.diskguard's "### WARN <ts> free disk ..."
_DISK = re.compile(r"^### (?:WARN )?\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)? free disk\b")
_EXIT = re.compile(r"^### (?:([A-Za-z0-9_]+) )?exit(?:ed)?(?: (-?\d+))?\b")

# A bash probe of the msys process table: "<pid>\t<ppid>\t<the bash -c body>" per bash process run as `bash -c`.
_PROBE = r"""for p in /proc/[0-9]*; do
  e=; read -r e < "$p/exename" 2>/dev/null; case "$e" in */bash|*/bash.exe) ;; *) continue;; esac
  pp=; read -r pp < "$p/ppid" 2>/dev/null
  a=(); mapfile -d '' a < "$p/cmdline" 2>/dev/null
  [ "${a[1]}" = "-c" ] || continue
  b="${a[2]}"; b="${b//$'\n'/ }"; b="${b//$'\t'/ }"
  printf '%s\t%s\t%s\n' "${p#/proc/}" "$pp" "${b:0:4000}"
done"""


# --------------------------------------------------------------------------------------------------------- parsing
@dataclass
class Loop:
    name: str
    body: str
    kind: str                       # scheduled | restart | service | bounded
    period_s: int | None = None
    offset_s: int | None = None
    until: float | None = None      # bounded loops: epoch after which the loop ends by design
    log_stem: str | None = None     # dated logs: <stem>_<date>.log
    log_fixed: str | None = None
    timeout_s: int | None = None


def parse_desk_start(text: str) -> dict[str, Loop]:
    out: dict[str, Loop] = {}
    for name, body in _START.findall(text):
        m, u = _SLOT.search(body), _UNTIL.search(body)
        if u:
            kind = "bounded"
        elif m:
            kind = "scheduled"
        elif body.startswith("while true"):
            kind = "restart"
        else:
            kind = "service"
        ld, lf, to = _LOGDATED.search(body), _LOGFIXED.search(body), _TIMEOUT.search(body)
        out[name] = Loop(name=name, body=body, kind=kind, period_s=int(m.group(1)) if m else None,
                         offset_s=int(m.group(3)) if m else None, until=float(u.group(1)) if u else None,
                         log_stem=ld.group(1) if ld else None, log_fixed=None if ld else (lf.group(1) if lf else None),
                         timeout_s=int(to.group(1)) if to else None)
    return out


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso[:19]).replace(tzinfo=UTC).timestamp()


@dataclass
class Ev:
    kind: str           # pass | exit | warn | disk (a disk stop) | tb (a Python traceback)
    ts: float | None    # the event's own timestamp, else the last timestamp seen before it
    label: str = "main"
    code: int | None = None
    retry: bool = False
    text: str = ""


def parse_log(lines: list[str]) -> list[Ev]:
    """`###` lines of a loop log, oldest first."""
    evs: list[Ev] = []
    ctx: float | None = None
    for raw in lines:
        line = raw.rstrip()
        if line.startswith(_TB):
            evs.append(Ev("tb", ctx, text=line[:160]))
            continue
        if not line.startswith("###"):
            continue
        mt = _ISO.search(line)
        ts = _epoch(mt.group(1)) if mt else None
        if ts is not None:
            ctx = ts
        if m := _PASS.match(line):
            evs.append(Ev("pass", ts, retry=bool(m.group(2)), text=line[:160]))
        elif _DISK.match(line):
            evs.append(Ev("disk", ctx, text=line[:200]))
        elif line.startswith("### WARN"):
            evs.append(Ev("warn", ctx, text=line[:200]))
        elif m := _EXIT.match(line):
            evs.append(Ev("exit", ctx, label=m.group(1) or "main", code=int(m.group(2)) if m.group(2) else None, text=line[:160]))
    return evs


def traceback_exits(evs: list[Ev], now: float | None = None, settle_s: float = 3600) -> list[Ev]:
    """For loops that log no `### exit N`: one inferred exit per finished pass, 1 when a Python traceback follows the
    pass start before the next pass, else 0. The newest pass counts once a traceback shows up or `settle_s` after its
    start (before that it may still be running)."""
    out: list[Ev] = []
    idx = [i for i, e in enumerate(evs) if e.kind == "pass" and not e.retry]
    for j, i in enumerate(idx):
        end = idx[j + 1] if j + 1 < len(idx) else len(evs)
        tb = any(e.kind == "tb" for e in evs[i + 1:end])
        settled = now is not None and evs[i].ts is not None and now - evs[i].ts > settle_s
        if tb or j + 1 < len(idx) or settled:
            out.append(Ev("exit", evs[i].ts, code=1 if tb else 0, text="inferred from traceback" if tb else "inferred"))
    return out


def _tail_lines(p: Path, nbytes: int = TAIL_BYTES) -> list[str]:
    with p.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - nbytes))
        data = f.read()
    if size > nbytes:                # drop the partial first line
        data = data[data.find(b"\n") + 1:]
    return [ln for ln in data.decode("utf-8", errors="replace").splitlines() if ln.startswith(("###", _TB))]


def log_files(loop: Loop, root: Path) -> list[Path]:
    """Newest-last list of the loop's log files (at most N_LOG_FILES)."""
    if loop.log_stem:
        d, stem = (root / loop.log_stem).parent, Path(loop.log_stem).name
        rx = re.compile(re.escape(stem) + r"_\d{6,8}\.log$")
        fs = sorted(p for p in d.glob(f"{stem}_*.log") if rx.match(p.name)) if d.is_dir() else []
        return fs[-N_LOG_FILES:]
    if loop.log_fixed:
        p = root / loop.log_fixed
        return [p] if p.exists() else []
    return []


# --------------------------------------------------------------------------------------------------------- processes
def _bash() -> str | None:
    env = os.environ.get("AI_TRADER_BASH")
    if env and Path(env).exists():
        return env
    cands: list[Path] = []
    git = shutil.which("git")
    if git:
        g = Path(git).resolve().parent.parent
        cands += [g / "usr" / "bin" / "bash.exe", g / "bin" / "bash.exe"]
    cands += [Path(r"C:\Program Files\Git\usr\bin\bash.exe"), Path(r"C:\Program Files\Git\bin\bash.exe")]
    for c in cands:
        if c.exists():
            return str(c)
    b = shutil.which("bash")
    if b and "system32" not in b.lower():   # never WSL's bash: it sees a different process table
        return b
    return None


def probe_processes(timeout: float = 3.0) -> dict[int, tuple[int, str]] | None:
    """pid -> (ppid, `bash -c` body) for every msys bash process; None when the probe is unavailable."""
    if sys.platform != "win32":
        procs: dict[int, tuple[int, str]] = {}
        proc = Path("/proc")
        if not proc.is_dir():
            return None
        for p in proc.iterdir():
            if not p.name.isdigit():
                continue
            try:
                a = (p / "cmdline").read_bytes().split(b"\0")
                ppid = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if len(a) > 2 and a[0].endswith(b"bash") and a[1] == b"-c":
                procs[int(p.name)] = (ppid, a[2].decode("utf-8", "replace").replace("\n", " ")[:4000])
        return procs
    bash = _bash()
    if not bash:
        return None
    try:
        r = subprocess.run([bash, "-c", _PROBE], capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    out: dict[int, tuple[int, str]] = {}
    for ln in r.stdout.decode("utf-8", "replace").splitlines():
        parts = ln.split("\t", 2)
        if len(parts) == 3 and parts[0].isdigit():
            out[int(parts[0])] = (int(parts[1]) if parts[1].isdigit() else 0, parts[2])
    return out


def _norm(body: str) -> str:
    return body.replace("\n", " ").replace("\t", " ")[:4000]


# --------------------------------------------------------------------------------------------------------- schedule
def slots_between(period: int, offset: int, t0: float, t1: float, active_dom: tuple[int, int] | None = None) -> list[float]:
    """Slot times k*period + offset in [t0, t1] (optionally only on UTC days of month lo..hi)."""
    if t1 < t0:
        return []
    k0, k1 = math.ceil((t0 - offset) / period), math.floor((t1 - offset) / period)
    if k1 - k0 > 20000:              # cap: callers only need counts beyond this
        k0 = k1 - 20000
    s = [k * period + offset for k in range(k0, k1 + 1)]
    if active_dom:
        lo, hi = active_dom
        s = [x for x in s if lo <= datetime.fromtimestamp(x, UTC).day <= hi]
    return s


# --------------------------------------------------------------------------------------------------------- checking
@dataclass
class Status:
    name: str
    kind: str
    cadence_s: int | None = None
    pid: int | None = None
    pid_state: str = "unknown"        # alive | dead | nopid | unknown
    loop_start: float | None = None
    body_current: bool | None = None
    copies: int | None = None
    log: str | None = None
    last_pass: float | None = None
    last_exit: dict = field(default_factory=dict)      # label -> code
    fail_streak: dict = field(default_factory=dict)    # label -> trailing non-zero count
    passes_24h: int | None = None
    missed_24h: int | None = None
    overdue: int | None = None
    in_progress_s: float | None = None
    exits_24h: int | None = None
    failed_exits_24h: int | None = None
    warns_24h: list = field(default_factory=list)
    disk_stops_24h: list = field(default_factory=list)
    outputs: list = field(default_factory=list)        # {path, newest, age_s, cadence_s, state}
    reads: list = field(default_factory=list)
    exit_source: str | None = "log"                    # log (### exit N) | traceback (inferred) | None
    checks: dict = field(default_factory=dict)         # data-freshness checks (flow_fresh, stream_staleness)
    state: str = "OK"                                  # OK | AMBER | RED | ENDED
    red: list = field(default_factory=list)
    amber: list = field(default_factory=list)
    note: str | None = None


def _age(s: float | None) -> str:
    if s is None:
        return "-"
    s = max(0.0, s)
    if s < 120:
        return f"{s:.0f}s"
    if s < 7200:
        return f"{s / 60:.0f}m"
    if s < 2 * DAY:
        return f"{s / 3600:.1f}h"
    return f"{s / DAY:.1f}d"


def _cad(s: int | None) -> str:
    if not s:
        return "-"
    return {60: "1m", 900: "15m", 3600: "1h", 14400: "4h", DAY: "1d"}.get(s, _age(s))


def _hm(t: float | None) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%m-%d %H:%M") if t else "-"


def _newest(root: Path, pattern: str) -> tuple[float | None, str | None]:
    if any(c in pattern for c in "*?["):
        base = root / Path(pattern).parent
        if "**" in pattern or any(c in str(Path(pattern).parent) for c in "*?["):
            return None, None       # one-level globs only (keeps the check fast)
        best: tuple[float | None, str | None] = (None, None)
        try:
            for p in base.glob(Path(pattern).name):
                m = p.stat().st_mtime
                if best[0] is None or m > best[0]:
                    best = (m, p.relative_to(root).as_posix())
        except OSError:
            pass
        return best
    p = root / pattern
    try:
        return p.stat().st_mtime, pattern
    except OSError:
        return None, None


def _when(x) -> float | None:
    """An output window bound from loops.yaml (ISO string, or a date / datetime parsed by YAML) as epoch seconds."""
    if x is None:
        return None
    if isinstance(x, datetime):
        return (x if x.tzinfo else x.replace(tzinfo=UTC)).timestamp()
    if not isinstance(x, str):           # a bare YAML date
        return datetime(x.year, x.month, x.day, tzinfo=UTC).timestamp()
    d = datetime.fromisoformat(x.replace("Z", "+00:00"))
    return (d if d.tzinfo else d.replace(tzinfo=UTC)).timestamp()


def slot_checked(loop: Loop, ov: dict | None = None) -> bool:
    """Scheduled loops, bounded loops with a parsed slot, and loops whose override sets slot_check with a cadence."""
    ov = ov or {}
    return (loop.kind == "scheduled" or (loop.kind == "bounded" and loop.period_s is not None)
            or bool(ov.get("slot_check") and ov.get("cadence_s")))


def load_overrides(root: Path) -> dict:
    p = root / LOOPS_YAML
    if not p.exists():
        return {}
    d = yaml.load(p.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    return d.get("loops") or {}


def reads_by_loop(root: Path) -> dict[str, list[str]]:
    p = root / "research" / "ledger" / "forward_reads.yaml"
    if not p.exists():
        return {}
    d = yaml.load(p.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    out: dict[str, list[str]] = {}
    for r in d.get("reads") or []:
        if r.get("feed") == "loop" and r.get("loop") and r.get("status") in ("running", "running_passive", "stalled"):
            out.setdefault(r["loop"], []).append(r["id"])
    return out


def check_loop(loop: Loop, root: Path, now: float, procs: dict[int, tuple[int, str]] | None, ov: dict | None = None,
               reads: list[str] | None = None) -> Status:
    ov = ov or {}
    cad = ov.get("cadence_s") or loop.period_s
    dom = tuple(ov["active_dom"]) if ov.get("active_dom") else None
    st = Status(name=loop.name, kind=loop.kind, cadence_s=cad, reads=list(reads or []), note=ov.get("note"))
    ended = loop.kind == "bounded" and loop.until is not None and now >= loop.until
    if ov.get("retired"):
        ended = True

    # ---- pid
    pf = root / RUN_DIR / f"{loop.name}.pid"
    if pf.exists():
        try:
            st.pid = int(pf.read_text(encoding="utf-8", errors="replace").strip().split()[0])
            st.loop_start = pf.stat().st_mtime
        except (OSError, ValueError, IndexError):
            st.pid = None
    body = _norm(loop.body)
    if procs is None:
        st.pid_state = "unknown" if st.pid else "nopid"
    else:
        tops = [pid for pid, (pp, b) in procs.items() if b == body and not (pp in procs and procs[pp][1] == body)]
        st.copies = len(tops)
        if st.pid is None:
            st.pid_state = "nopid"
        elif st.pid in procs:
            st.pid_state = "alive"
            st.body_current = procs[st.pid][1] == body
        else:
            st.pid_state = "dead"
        if st.copies > 1:
            st.red.append(f"{st.copies} copies of the loop are running (pids {', '.join(map(str, sorted(tops)))}): "
                          "concurrent passes tear non-atomic outputs")
        if not ended:
            if st.pid_state in ("dead", "nopid"):
                if st.copies:
                    st.amber.append(f"pidfile {'pid ' + str(st.pid) + ' dead' if st.pid else 'missing'}, but the loop body "
                                    f"runs as pid {tops[0]} (stale pidfile)")
                else:
                    st.red.append(f"loop not running (pid {st.pid} dead)" if st.pid else "loop not running (no pidfile)")
            elif st.body_current is False:
                st.amber.append(f"pid {st.pid} runs an older loop body (desk_start.sh changed since {_hm(st.loop_start)}); "
                                "restart the loop to pick it up")

    # ---- log
    files = log_files(loop, root)
    evs: list[Ev] = []
    for p in files:
        try:
            evs += parse_log(_tail_lines(p))
        except OSError:
            continue
    if files:
        st.log = files[-1].relative_to(root).as_posix() if files[-1].is_relative_to(root) else str(files[-1])
    passes = [e for e in evs if e.kind == "pass" and e.ts is not None]
    exits = [e for e in evs if e.kind == "exit"]
    slotted = slot_checked(loop, ov)
    if not exits and slotted:
        exits = traceback_exits(evs, now, min(cad or 3600, 3600))
        st.exit_source = "traceback" if exits else None
    st.last_pass = max((e.ts for e in passes), default=None)
    for e in exits:
        st.last_exit[e.label] = e.code
        st.fail_streak[e.label] = (st.fail_streak.get(e.label, 0) + 1) if (e.code is None or e.code != 0) else 0
    if loop.kind != "restart":   # exits without a code ("### exited; restart") only mean something for restart loops
        st.fail_streak = {k: v for k, v in st.fail_streak.items() if st.last_exit.get(k) is not None or v == 0}
    day_ago = now - DAY
    st.warns_24h = [e.text for e in evs if e.kind == "warn" and e.ts is not None and e.ts >= day_ago]
    if st.warns_24h:
        st.red.append(f"{len(st.warns_24h)} `### WARN` line(s) in 24 h; last: {st.warns_24h[-1][4:120]}")
    st.disk_stops_24h = [e.text for e in evs if e.kind == "disk" and e.ts is not None and e.ts >= day_ago]
    if st.disk_stops_24h and not ended:
        st.amber.append(f"{len(st.disk_stops_24h)} disk-stop line(s) in 24 h (free disk under the floor; nothing written); "
                        f"last: {st.disk_stops_24h[-1][4:120]}")

    if slotted and cad and not ended:
        per, off = (loop.period_s or cad), (loop.offset_s or 0)
        if ov.get("cadence_s"):
            per, off = cad, ov.get("offset_s", off)
        st.passes_24h = sum(1 for e in passes if e.ts >= day_ago and not e.retry)
        t_hi = now - GRACE_S
        if files or st.last_pass:
            look = now - max(DAY, per)           # a weekly loop's missed slot stays visible for a week
            lo = max(look, st.loop_start or look)
            starts = sorted(e.ts for e in passes)
            missed = 0
            for s in slots_between(per, off, lo, t_hi, dom):
                if not any(s - 120 <= t < s + per for t in starts):
                    missed += 1
            st.missed_24h = missed
        base = max(st.last_pass or -math.inf, st.loop_start or -math.inf)
        if base > -math.inf:
            st.overdue = len(slots_between(per, off, base + 1, t_hi, dom))
        # a pass still running: the last pass start is after the last main exit
        main_exits = [e for e in exits if e.label == "main" and e.ts is not None]
        if st.exit_source == "log" and exits and passes and (not main_exits or passes[-1].ts > main_exits[-1].ts) and evs[-1].kind != "exit":
            st.in_progress_s = now - passes[-1].ts
            if st.in_progress_s > per + GRACE_S:
                st.amber.append(f"pass started {_hm(passes[-1].ts)} still running after {_age(st.in_progress_s)} "
                                f"(cadence {_cad(per)}): later slots are being dropped")
        for lab, k in st.fail_streak.items():
            if k >= 2:
                st.red.append(f"{k} consecutive failed passes ({lab} exit {st.last_exit.get(lab)})")
            elif k == 1:
                st.amber.append(f"last pass failed ({lab} exit {st.last_exit.get(lab)})")
        if st.overdue is not None and st.overdue >= 2:
            st.red.append(f"no pass for {st.overdue} slots (last pass {_hm(st.last_pass)}, cadence {_cad(per)})")
        elif st.missed_24h:
            st.amber.append(f"{st.missed_24h} slot(s) without a pass in 24 h ({st.passes_24h} passes)")
        if st.last_pass is None and not st.red:
            st.amber.append(f"no pass logged yet (loop started {_hm(st.loop_start)}; first slot "
                            f"{_hm((slots_between(per, off, (st.loop_start or now) + 1, now + 40 * DAY, dom) or [None])[0])})")
    elif loop.kind == "restart" and not ended:
        ex24 = [e for e in exits if e.ts is not None and e.ts >= day_ago]
        st.exits_24h = len(ex24)
        st.failed_exits_24h = sum(1 for e in ex24 if e.code is None or e.code != 0)
        if st.failed_exits_24h >= 2:
            st.red.append(f"{st.failed_exits_24h} crashes/restarts in 24 h (last {ex24[-1].text[4:60]})")
        elif st.exits_24h:
            st.amber.append(f"{st.exits_24h} restart(s) in 24 h")

    # ---- outputs
    for o in ov.get("outputs") or []:
        o = {"path": o} if isinstance(o, str) else dict(o)
        ocad = int(o.get("cadence_s") or cad or 0)
        lag = int(o.get("lag_s") if o.get("lag_s") is not None else (min(loop.timeout_s, ocad) if loop.timeout_s else min(ocad // 2, 1800)))
        mt, path = _newest(root, o["path"])
        rec = {"path": path or o["path"], "newest": mt, "age_s": (now - mt) if mt else None, "cadence_s": ocad, "state": "OK"}
        w_from, w_until = _when(o.get("from")), _when(o.get("until"))
        if (w_from is not None and now < w_from) or (w_until is not None and now > w_until):
            rec["state"] = "OFF"             # outside its [from, until] window: not judged
            st.outputs.append(rec)
            continue
        if ended or not ocad:
            st.outputs.append(rec)
            continue
        ref = max(mt or -math.inf, st.loop_start or -math.inf, w_from or -math.inf)   # judged from the later of start / from
        limit = 2 * ocad + lag
        if ref == -math.inf or now - ref > limit:
            rec["state"] = "RED"
            st.red.append(f"output {rec['path']} " + (f"{_age(rec['age_s'])} old" if mt else "missing") +
                          f" (> 2 x {_cad(ocad)} + {_age(lag)})")
        elif mt is None or now - mt > limit:
            rec["state"] = "PENDING"
            st.amber.append(f"output {rec['path']} " + (f"{_age(rec['age_s'])} old" if mt else "not written yet") +
                            f"; loop started {_hm(st.loop_start)}, waiting for its first pass")
        st.outputs.append(rec)

    st.state = "ENDED" if ended and not st.red else ("RED" if st.red else ("AMBER" if st.amber else "OK"))
    return st


# --------------------------------------------------------------------------------------------------------- data freshness
def _yaml(p: Path) -> dict:
    try:
        return yaml.load(p.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    except OSError:
        return {}


def log_times(p: Path, nbytes: int = 256 << 10) -> list[float]:
    """Timestamps (epoch s) of the timestamped lines in the last `nbytes` of a log, in file order."""
    with p.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - nbytes))
        data = f.read()
    if size > nbytes:
        data = data[data.find(b"\n") + 1:]
    out = []
    for ln in data.decode("utf-8", errors="replace").splitlines():
        m = _ISO.search(ln[:80])
        if m:
            out.append(_epoch(m.group(1)))
    return out


def last_resume(times: list[float], gap_s: float = RESUME_GAP_S) -> float | None:
    """The first line after the newest gap > gap_s between consecutive log lines (a resume from standby, or a hang)."""
    for a, b in zip(reversed(times[:-1]), reversed(times[1:])):
        if b - a > gap_s:
            return b
    return None


def _part_ms(p: Path) -> int | None:
    m = re.match(r"part-(\d{12,14})-", p.name)          # at-store names parts part-<write ms>-<id>.parquet
    return int(m.group(1)) if m else None


def flow_freshness(root: Path, now: float, cfg: dict, settings: dict | None = None, ref: float | None = None) -> dict:
    """Per-connection activity of the collector at its newest flow_3s flush (see the module docstring)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    settings = settings or {}
    syms = [str(x).upper() for x in (cfg.get("symbols") or [])]
    cat, venue = cfg.get("category", "linear"), cfg.get("venue", "bybit")
    max_sil = float(cfg.get("max_silence_s", 120))
    flush_s = float(((settings.get("flow") or {}).get("flush_secs")) or 300)
    lake = root / ((settings.get("paths") or {}).get("lake") or "data/lake")
    base = lake / "flow_3s" / f"venue={venue}" / f"category={cat}"
    ref = ref if ref is not None else -math.inf
    limit = 2 * flush_s + max_sil
    out = {"category": cat, "max_silence_s": max_sil, "flush_s": flush_s, "ref": None if ref == -math.inf else ref,
           "flush": None, "flush_age_s": None, "symbols": {}, "red": [], "amber": []}
    dates = sorted(d for d in base.glob("date=*") if d.is_dir())[-2:] if base.is_dir() else []
    files = sorted(((ms, p) for d in dates for p in d.glob("part-*.parquet") if (ms := _part_ms(p))), reverse=True)
    if not files:
        if now - ref > limit:
            out["red"].append(f"no flow_3s file for category={cat} in the lake")
        return out
    flush = files[0][0] / 1000
    out.update(flush=flush, flush_age_s=now - flush)
    if now - max(flush, ref) > limit:
        out["red"].append(f"no flow_3s flush ({cat}) for {_age(now - flush)} (> 2 x {_age(flush_s)} + {_age(max_sil)}; "
                          f"newest {_hm(flush)})")
    lo_ms = files[0][0] - FLOW_LOOKBACK_S * 1000
    todo = set(syms)
    found: dict[str, float] = {}
    for ms, p in files:
        if not todo or ms < lo_ms:
            break
        try:
            t = pq.read_table(p, columns=["symbol", "event_ts", "n_buy", "n_sell", "book_updates"])
        except Exception:  # noqa: BLE001  (a part being written or unreadable: older parts decide)
            continue
        t = t.filter(pc.is_in(t["symbol"], value_set=pa.array(sorted(todo))))
        if not t.num_rows:
            continue
        trades = pc.add(pc.fill_null(t["n_buy"], 0), pc.fill_null(t["n_sell"], 0))
        t = t.filter(pc.or_(pc.greater(trades, 0), pc.greater(pc.fill_null(t["book_updates"], 0), 0)))
        for sym in set(t["symbol"].to_pylist()) & todo:
            ts = pc.max(t.filter(pc.equal(t["symbol"], sym))["event_ts"]).cast(pa.int64()).as_py()
            found[sym] = ts / 1000 + 3.0          # the 3 s candle's end
            todo.discard(sym)
    stale = []
    for sym in syms:
        end = found.get(sym)
        sil = max(0.0, flush - max(end if end is not None else lo_ms / 1000, ref))
        out["symbols"][sym] = {"active_end": end, "silence_s": sil, "age_s": (now - end) if end is not None else None,
                               "lower_bound": end is None}
        if sil > max_sil:
            stale.append((sym, sil, end is None))
    if stale:
        txt = ", ".join(f"{s} {'>= ' if lb else ''}{_age(x)}" for s, x, lb in stale)
        msg = (f"flow_3s ({cat}) connection(s) silent at the {_hm(flush)} flush: {txt} since the last candle with a trade or "
               f"book update (limit {_age(max_sil)})")
        if len(stale) == len(syms):
            out["red"].append(msg + "; every probe connection is silent")
        elif any(x > limit for _s, x, _lb in stale):
            out["red"].append(msg)
        else:
            out["amber"].append(msg)
    return out


def _dur_ms(s) -> int | None:
    m = re.fullmatch(r"(\d+)\s*(min|m|h|d|s|w)", str(s).strip().lower())
    if not m:
        return None
    return int(m.group(1)) * {"s": 1, "m": 60, "min": 60, "h": 3600, "d": DAY, "w": 7 * DAY}[m.group(2)] * 1000


def _symbols(v, root: Path) -> list[str]:
    if isinstance(v, str):               # live.symbols may name a universe file
        try:
            txt = (root / v).read_text(encoding="utf-8")
        except OSError:
            return []
        return [x.upper() for ln in txt.splitlines() for x in re.split(r"[\s,]+", ln.split("#", 1)[0]) if x]
    return [str(x).upper() for x in (v or [])]


def updater_streams(live: dict, root: Path, latency: dict | None = None) -> dict[str, tuple[str | None, int, int]]:
    """Stream key -> (symbol or None, step ms, lag ms) as crates/atx/src/updater.rs builds and schedules them (funding
    is polled on a timer, has no due time and is left out). The instrument snapshot has lag -1: due 00:05 UTC next day."""
    lat = latency or {}
    grace = int(live.get("bar_grace_secs", 5)) * 1000
    out: dict[str, tuple[str | None, int, int]] = {}

    def alt(k: str) -> int:
        return int(lat.get(k, DAY * 1000))           # the Rust default: a day

    def add(key: str, sym: str | None, step: int | None) -> None:
        if step:
            out[key] = (sym, step, step + grace)

    oi = live.get("open_interest")
    iv = oi.get("interval") if isinstance(oi, dict) else (oi if isinstance(oi, str) else None)
    for sym in _symbols(live.get("symbols"), root):
        for pt in live.get("price_types") or []:
            for fq in live.get("bar_freqs") or []:
                add(f"bars/{pt}/{fq}/{sym}", sym, _dur_ms(fq))
        if iv:
            add(f"open_interest/{iv}/{sym}", sym, _dur_ms(iv))
    res = int(live.get("dvol_resolution", 3600)) * 1000
    for c in live.get("dvol") or []:
        out[f"dvol/{str(c).upper()}"] = (None, res, res + alt("deribit_dvol") + grace)
    if live.get("fng"):
        out["fng"] = (None, DAY * 1000, alt("alternative_me_fng"))
    if live.get("instruments"):
        out["instruments"] = (None, DAY * 1000, -1)
    if live.get("stablecoins"):
        out["stablecoins"] = (None, DAY * 1000, DAY * 1000 + alt("defillama_stablecoins") + grace)
    for c in live.get("deribit_funding") or []:
        out[f"deribit_funding/{str(c).upper()}"] = (None, 3_600_000, 3_600_000 + alt("deribit_funding") + grace)
    for e in live.get("extra") or []:
        k = e.get("kind")
        for sym in (str(x).upper() for x in e.get("symbols") or []):
            if k == "open_interest":
                add(f"open_interest/{e.get('interval')}/{sym}", sym, _dur_ms(e.get("interval")))
            elif k == "ls_ratio":
                add(f"ls_ratio/{e.get('period')}/{sym}", sym, _dur_ms(e.get("period")))
            elif k == "bars":
                add(f"bars/{e.get('price_type')}/{e.get('freq')}/{sym}", sym, _dur_ms(e.get("freq")))
    return out


def listed_symbols(root: Path, settings: dict, category: str = "linear") -> tuple[set[str] | None, str | None]:
    """Symbols in the newest daily instrument snapshot (it holds trading instruments only), or (None, None)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    lake = root / ((settings.get("paths") or {}).get("lake") or "data/lake")
    d = lake / "instruments" / "venue=bybit"
    files = sorted(((ms, p) for p in d.glob("part-*.parquet") if (ms := _part_ms(p))), reverse=True) if d.is_dir() else []
    for _ms, p in files[:3]:
        try:
            t = pq.read_table(p, columns=["category", "symbol"])
        except Exception:  # noqa: BLE001
            continue
        t = t.filter(pc.equal(t["category"], category))
        if t.num_rows:
            return {str(x).upper() for x in t["symbol"].to_pylist()}, p.name
    return None, None


def stream_staleness(root: Path, now: float, cfg: dict, settings: dict | None = None, ref: float | None = None,
                     latency: dict | None = None) -> dict:
    """The updater heartbeat's `max staleness`, per stream and without delisted symbols (see the module docstring)."""
    settings = settings or {}
    live = settings.get("live") or {}
    factor = float(cfg.get("factor", 2.0))
    ref = ref if ref is not None else -math.inf
    out = {"factor": factor, "ref": None if ref == -math.inf else ref, "streams": 0, "judged": 0, "no_cursor": 0,
           "stale": [], "delisted": [], "snapshot": None, "max_staleness": None, "max_staleness_all": None, "red": [], "amber": []}
    cf = root / (live.get("cursor_file") or "data/state/updater_cursor.json")
    try:
        cur = (json.loads(cf.read_text(encoding="utf-8")) or {}).get("streams") or {}
    except (OSError, ValueError):
        out["amber"].append(f"updater cursor file {cf.name} unreadable or missing: stream staleness not judged")
        return out
    streams = updater_streams(live, root, latency)
    listed, snap = listed_symbols(root, settings)
    out["streams"], out["snapshot"] = len(streams), snap
    if listed is not None:
        out["delisted"] = sorted({s for s, _st, _lg in streams.values() if s} - listed)
    gone = set(out["delisted"])
    now_ms = now * 1000
    worst, worst_all = (-math.inf, None), (-math.inf, None)
    for key, (sym, step, lag) in streams.items():
        c = cur.get(key)
        if c is None:
            out["no_cursor"] += 1
            continue
        due = (c - c % (DAY * 1000) + DAY * 1000 + 300_000) if lag < 0 else c + step + lag
        over = now_ms - due
        if over > worst_all[0]:
            worst_all = (over, key)
        if sym in gone:
            continue
        out["judged"] += 1
        if over > worst[0]:
            worst = (over, key)
        if now_ms - max(due, ref * 1000) > factor * step:
            out["stale"].append({"stream": key, "symbol": sym, "overdue_s": over / 1000, "step_s": step / 1000})

    def fmt(w):
        return {"stream": w[1], "overdue_s": max(0.0, w[0] / 1000)} if w[1] else None
    out["max_staleness"], out["max_staleness_all"] = fmt(worst), fmt(worst_all)
    if out["stale"]:
        by = sorted({x["symbol"] or x["stream"] for x in out["stale"]})
        top = sorted(out["stale"], key=lambda x: -x["overdue_s"])[:4]
        msg = (f"{len(out['stale'])} updater stream(s) overdue > {factor:g} x their period on {len(by)} symbol(s) / feed(s): "
               + ", ".join(f"{x['stream']} {_age(x['overdue_s'])}" for x in top) + (" ..." if len(out["stale"]) > 4 else ""))
        (out["red"] if len(by) >= 3 or len(out["stale"]) >= 0.1 * max(1, out["judged"]) else out["amber"]).append(msg)
    return out


FRESHNESS = {"flow_fresh": flow_freshness, "stream_staleness": stream_staleness}


def add_freshness(st: Status, loop: Loop, root: Path, now: float, ov: dict, settings: dict, latency: dict) -> None:
    """Run the loop's data-freshness checks (loops.yaml flow_fresh / stream_staleness) and fold them into its state."""
    keys = [k for k in FRESHNESS if ov.get(k)]
    if not keys or st.state == "ENDED":
        return
    running = st.pid_state in ("alive", "unknown") or bool(st.copies)
    files = log_files(loop, root)
    try:
        resume = last_resume(log_times(files[-1])) if files else None
    except OSError:
        resume = None
    ref = max((x for x in (st.last_pass, st.loop_start, resume) if x is not None), default=None)
    for k in keys:
        cfg = ov[k] if isinstance(ov[k], dict) else {}
        try:
            kw = {"latency": latency} if k == "stream_staleness" else {}
            r = FRESHNESS[k](root, now, cfg, settings, ref, **kw)
        except Exception as e:  # noqa: BLE001  (a broken check must not hide the loop table)
            r = {"red": [], "amber": [f"{k} check failed: {type(e).__name__}: {str(e)[:120]}"]}
        r["resume"], r["judged_now"] = resume, running
        st.checks[k] = r
        if running:                      # a stopped loop is RED by the pid rule already
            st.red += r.get("red", [])
            st.amber += r.get("amber", [])
    st.state = "RED" if st.red else ("AMBER" if st.amber else "OK")


def freshness_lines(res: dict) -> list[str]:
    """One digest line per freshness check (the values, not only the flags)."""
    out = []
    for s in res["loops"]:
        f = s.checks.get("flow_fresh")
        if f and f.get("symbols"):
            parts = ", ".join(f"{k} {'>=' if v['lower_bound'] else ''}{_age(v['silence_s'])}" for k, v in f["symbols"].items())
            out.append(f"Collector flow_3s ({f['category']}) at the {_hm(f['flush'])} flush (age {_age(f['flush_age_s'])}): {parts} "
                       f"since the last active candle (limit {_age(f['max_silence_s'])})")
        u = s.checks.get("stream_staleness")
        if u and "judged" in u:
            ms = u.get("max_staleness") or {}
            worst = (f"max staleness {_age(ms['overdue_s'])} ({ms['stream']})" if ms.get("overdue_s") else "none overdue")
            line = f"Updater streams: {len(u['stale'])} / {u['judged']} listed streams overdue > {u['factor']:g} x period; {worst}"
            if u.get("delisted"):
                line += (f"; ignored as no longer listed but still in live.symbols: {', '.join(u['delisted'])} "
                         "(removing them is a user decision)")
            out.append(line)
    return out


def check(root: Path | None = None, now: float | None = None, procs: dict | None | bool = True) -> dict:
    """Check every desk_start.sh loop. `procs=True` probes the live process table; tests pass a dict (or None)."""
    root = Path(root or ROOT)
    t0 = time.monotonic()
    now = time.time() if now is None else now
    loops = parse_desk_start((root / DESK_START).read_text(encoding="utf-8"))
    pr = probe_processes() if procs is True else procs
    ovs, rbl = load_overrides(root), reads_by_loop(root)
    sts = [check_loop(lp, root, now, pr, ovs.get(lp.name), rbl.get(lp.name)) for lp in loops.values()]
    if any(k in (ovs.get(s.name) or {}) for s in sts for k in FRESHNESS):
        settings = _yaml(root / SETTINGS)
        latency = ((_yaml(root / DATASOURCES).get("defaults") or {}).get("known_ts_latency_ms")) or {}
        for s in sts:
            add_freshness(s, loops[s.name], root, now, ovs.get(s.name) or {}, settings, latency)
    unknown = sorted(set(ovs) - set(loops))
    orphan_reads = sorted(set(rbl) - set(loops))
    return {"as_of": datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"), "probe": pr is not None,
            "loops": sts, "unknown_overrides": unknown, "reads_without_loop": orphan_reads,
            "secs": round(time.monotonic() - t0, 2)}


# --------------------------------------------------------------------------------------------------------- reporting
def _exit_str(s: Status) -> str:
    if not s.last_exit:
        return "-"
    streak = s.kind != "restart"
    txt = " ".join(f"{'' if k == 'main' else k + ':'}{'?' if v is None else v}" + (f"x{s.fail_streak.get(k)}" if streak and s.fail_streak.get(k, 0) > 1 else "")
                   for k, v in s.last_exit.items())
    return txt + ("~" if s.exit_source == "traceback" else "")


def _out_str(s: Status) -> str:
    if not s.outputs:
        return "-"
    worst = max(s.outputs, key=lambda o: (o["age_s"] is None, o["age_s"] or 0))
    return _age(worst["age_s"]) if worst["newest"] else "none"


def table(res: dict, only_flagged: bool = False) -> list[str]:
    now = datetime.fromisoformat(res["as_of"]).timestamp()
    rows = ["| loop | kind | cad | pid | last pass | exit | 24h pass/miss | output age | reads | state |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for s in res["loops"]:
        if only_flagged and s.state in ("OK", "ENDED"):
            continue
        pid = {"alive": "ok", "dead": "DEAD", "nopid": "none", "unknown": "?"}[s.pid_state]
        if s.copies and s.copies > 1:
            pid += f" x{s.copies}"
        if s.body_current is False:
            pid += " old"
        lp = _age(now - s.last_pass) if s.last_pass else "-"
        if s.in_progress_s is not None:
            lp += " (running)"
        pm = f"{s.passes_24h}/{s.missed_24h if s.missed_24h is not None else '-'}" if s.passes_24h is not None else (
            f"{s.exits_24h} restarts" if s.exits_24h else "-")
        rows.append(f"| {s.name} | {s.kind[:5]} | {_cad(s.cadence_s)} | {pid} | {lp} | {_exit_str(s)} | {pm} | {_out_str(s)} | "
                    f"{len(s.reads) or ''} | {s.state} |")
    return rows


def items(res: dict, level: str = "RED") -> list[str]:
    out = []
    for s in res["loops"]:
        lst = s.red if level == "RED" else s.amber
        for x in lst:
            feeds = f" [feeds {len(s.reads)} read(s): {', '.join(s.reads[:4])}{' ...' if len(s.reads) > 4 else ''}]" if s.reads else ""
            out.append(f"- **{s.name}**: {x}{feeds}")
    return out


def digest(res: dict, max_lines: int = 60) -> list[str]:
    n = {k: sum(1 for s in res["loops"] if s.state == k) for k in ("RED", "AMBER", "OK", "ENDED")}
    red, amber = items(res, "RED"), items(res, "AMBER")
    lines = [f"# Feeds (liveness) {res['as_of'][:16]}Z",
             (f"{len(res['loops'])} desk_start loops: **{n['RED']} RED**, {n['AMBER']} AMBER, {n['OK']} OK, {n['ENDED']} ended"
              f" · process probe {'ok' if res['probe'] else 'UNAVAILABLE (pid checks skipped)'} · {res['secs']}s")]
    if res.get("reads_without_loop"):
        lines.append(f"Ledger loops not in desk_start.sh: {', '.join(res['reads_without_loop'])}")
    lines += freshness_lines(res)
    lines += ["", "## RED"] + (red or ["- none"])
    lines += ["", "## AMBER"] + (amber[:15] or ["- none"]) + ([f"- ... {len(amber) - 15} more"] if len(amber) > 15 else [])
    flagged = table(res, only_flagged=True)
    if len(flagged) > 2:
        lines += [""] + flagged
    ok = [s.name for s in res["loops"] if s.state == "OK"]
    lines += ["", f"OK: {', '.join(ok) or '-'}"]
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [f"... truncated ({len(lines) - max_lines + 1} lines); full table: python -m ai_trader.ops.liveness"]
    return lines


def to_json(res: dict) -> dict:
    return {**res, "loops": [asdict(s) for s in res["loops"]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--all", action="store_true", help="full table (default: digest)")
    ap.add_argument("--strict", action="store_true", help="exit 1 when any loop is RED")
    a = ap.parse_args(argv)
    res = check()
    if a.json:
        print(json.dumps(to_json(res), indent=1, default=str))
    elif a.all:
        print("\n".join(table(res) + ["", "## RED"] + (items(res, "RED") or ["- none"]) + ["", "## AMBER"] + (items(res, "AMBER") or ["- none"])))
    else:
        print("\n".join(digest(res)))
    return 1 if a.strict and any(s.state == "RED" for s in res["loops"]) else 0


if __name__ == "__main__":
    sys.exit(main())
