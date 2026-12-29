"""Compute governor for parallel research agents (Windows, stdlib only).

    python scripts/ops/governor.py run --mb 1200 [--slots heavy] [--threads 2] [--name WS07] -- <command ...>
        waits for a free slot of the pool AND enough free RAM (requested + headroom), caps BLAS / Polars / Torch threads,
        runs the command inside a Windows Job Object with a hard memory limit (the whole process tree; the OS refuses
        allocations past it and the job is killed on exit), logs start / end / peak to data/run/governor.jsonl.
    python scripts/ops/governor.py lock <name> -- <command ...>
        runs the command while holding a named machine-wide mutex (e.g. `repo` for registry / diary / git writes).
    python scripts/ops/governor.py status
        free RAM, slots in use, running jobs.

Free physical RAM (MB) is logged at admission (`free_mb` on the 'start' line, with `reserved_mb`) and again when the job
exits (`free_mb` on its 'end' line) (INFRAUD D-GOV-3). Admission holds the `governor-admit` mutex and keeps a short
reservation: a job admitted within RESERVE_S (10 s) of earlier admissions also subtracts their --mb (they may not have
allocated yet), so jobs started together cannot all pass on the same free-RAM reading. Caps and slots are unchanged.

A job that is killed or times out also gets an 'end' line with rc "killed" (DCHK-9 D-GOV-4): the governor logs it itself
on Ctrl-C / Ctrl-Break / SIGTERM and on console close, logoff or shutdown; a governor terminated outright (TerminateProcess,
e.g. a `timeout` wrapper) cannot log, so every later `run` and `status` reaps such starts: a start whose governor pid
(`gpid`) is gone with no 'end' gets {"event": "end", "rc": "killed", "inferred": true}.

Pools: heavy (default 4 slots: fits, data loads, simulations) and light (8 slots: tests, small scripts). The defaults keep
headroom for the live desk and the user's own applications; the user's processes are never touched.
"""

from __future__ import annotations

import argparse
import ctypes
import signal
import threading
import ctypes.wintypes as wt
import json
import msvcrt
import os
import subprocess
import sys
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data" / "run"
SLOTS = {"heavy": 4, "light": 8}
HEADROOM_MB = 1500
LOG = RUN / "governor.jsonl"
RESERVE_S = 10.0               # an admitted job's --mb counts against later admissions for its first 10 s (D-GOV-3)

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_mb() -> int:
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullAvailPhys // (1024 * 1024))


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD), ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD)]


class EXT_LIMIT(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
REAP_TAIL_BYTES = 2 << 20      # starts older than the log's last 2 MiB (days of jobs) are not reaped
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x20
BELOW_NORMAL_PRIORITY_CLASS = 0x4000
JobObjectExtendedLimitInformation = 9
PROCESS_ALL_ACCESS = 0x1F0FFF


def make_job(mb: int):
    job = k32.CreateJobObjectW(None, None)
    info = EXT_LIMIT()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PRIORITY_CLASS
    info.BasicLimitInformation.PriorityClass = BELOW_NORMAL_PRIORITY_CLASS   # the desk and the user's apps keep priority
    info.JobMemoryLimit = mb * 1024 * 1024
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
    return job


def job_peak_mb(job) -> int:
    info = EXT_LIMIT()
    k32.QueryInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info), None)
    return int(info.PeakJobMemoryUsed // (1024 * 1024))


def _try_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    try:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return f
    except OSError:
        f.close()
        return None


def load_reservations(now: float) -> list[dict]:
    """Admissions of the last RESERVE_S seconds ({ts, mb, gpid, name}); a missing or unreadable file is no reservation."""
    try:
        recs = json.loads((RUN / "governor_reserve.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for r in recs if isinstance(recs, list) else []:
        try:
            if 0 <= now - float(r["ts"]) < RESERVE_S and int(r["mb"]) > 0:
                out.append(r)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def save_reservations(recs: list[dict]) -> None:
    p = RUN / "governor_reserve.json"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(recs), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass                   # a lost reservation only falls back to the old free-RAM rule


def acquire_slot(pool: str, mb: int, name: str):
    """Wait for a free slot and free RAM - reserved - mb >= HEADROOM_MB. Returns (lock file, slot, waited s, free MB, reserved MB)."""
    waited = 0.0
    while True:
        with mutex("governor-admit"):
            now = time.time()
            res = load_reservations(now)
            held = sum(int(r["mb"]) for r in res)
            free = free_mb()
            if free - held - mb >= HEADROOM_MB:
                for i in range(SLOTS[pool]):
                    f = _try_lock(RUN / "slots" / f"{pool}{i}.lock")
                    if f is not None:
                        save_reservations(res + [{"ts": now, "mb": mb, "gpid": os.getpid(), "name": name}])
                        return f, i, waited, free, held
        time.sleep(5)
        waited += 5
        if waited % 300 == 0:
            print(f"[governor] {name}: waiting {int(waited)}s for a {pool} slot / {mb} MB (free {free_mb()} MB)", file=sys.stderr, flush=True)


def log(rec: dict) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    with mutex("governor-log"):
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------------------------------- killed jobs (D-GOV-4)
class FILETIME(ctypes.Structure):
    _fields_ = [("lo", wt.DWORD), ("hi", wt.DWORD)]


def pid_alive(pid: int, started: float | None = None) -> bool:
    """Is `pid` a running process that existed at `started` (a reused pid created later counts as gone)? Unknown -> True."""
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return ctypes.get_last_error() == 5          # access denied: some process holds the pid; don't reap it
    try:
        code = wt.DWORD()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return True
        if code.value != STILL_ACTIVE:
            return False
        if started is not None:
            c, e, kt, ut = FILETIME(), FILETIME(), FILETIME(), FILETIME()
            if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
                created = ((c.hi << 32) | c.lo) / 1e7 - 11644473600.0
                if created > started + 5:
                    return False
        return True
    finally:
        k32.CloseHandle(h)


def _tail_records(nbytes: int = REAP_TAIL_BYTES) -> list[dict]:
    if not LOG.exists():
        return []
    with LOG.open("rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - nbytes))
        data = f.read()
    if size > nbytes:
        data = data[data.find(b"\n") + 1:]
    out = []
    for ln in data.decode("utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def open_starts(recs: list[dict]) -> list[dict]:
    """Starts that carry a governor pid and have no later 'end' from that governor."""
    live: dict[int, dict] = {}
    for r in recs:
        g = r.get("gpid")
        if g is None:
            continue
        if r.get("event") == "start":
            live[g] = r
        elif r.get("event") == "end" and g in live and r.get("ts", 0) >= live[g].get("ts", 0):
            live.pop(g)
    return list(live.values())


def reap(now: float | None = None, alive=None) -> list[dict]:
    """Log an inferred 'killed' end for every open start whose governor is gone. Returns the records written."""
    if not LOG.exists():
        return []
    alive = alive or pid_alive
    now = time.time() if now is None else now
    out = []
    with mutex("governor-log"):
        for r in open_starts(_tail_records()):
            if r["gpid"] == os.getpid() or alive(r["gpid"], r.get("ts")):
                continue
            out.append({"ts": now, "event": "end", "name": r.get("name"), "slot": r.get("slot"), "rc": "killed", "gpid": r["gpid"],
                        "secs": None, "peak_mb": None, "cap_mb": r.get("mb"), "inferred": True,
                        "note": f"governor pid {r['gpid']} gone without an end line (killed / timed out); reaped by pid {os.getpid()}"})
        if out:
            with LOG.open("a", encoding="utf-8") as f:
                for rec in out:
                    f.write(json.dumps(rec) + "\n")
    return out


class EndOnce:
    """Writes the job's single 'end' line: the normal one, or rc 'killed' from a signal / console-close handler."""

    def __init__(self, base: dict) -> None:
        self.base, self.done, self.lock = base, False, threading.Lock()

    def end(self, **kw) -> bool:
        with self.lock:
            if self.done:
                return False
            self.done = True
        log({"ts": time.time(), "event": "end", **self.base, "free_mb": free_mb(), **kw})
        return True


_CTRL_HANDLER = None           # keeps the ctypes callback alive


def install_kill_handlers(ender: EndOnce, t0: float) -> None:
    def killed(why: str) -> None:
        ender.end(rc="killed", signal=why, secs=round(time.time() - t0, 1))

    def on_signal(signum, _frame):
        killed(signal.Signals(signum).name)
        raise SystemExit(128 + int(signum))

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), on_signal)
            except (OSError, ValueError):
                pass
    global _CTRL_HANDLER
    names = {2: "CTRL_CLOSE_EVENT", 5: "CTRL_LOGOFF_EVENT", 6: "CTRL_SHUTDOWN_EVENT"}

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.DWORD)
    def on_ctrl(ev):
        if ev in names:
            killed(names[ev])
            return True
        return False                                  # Ctrl-C / Ctrl-Break: the signal handlers above
    _CTRL_HANDLER = on_ctrl
    k32.SetConsoleCtrlHandler(on_ctrl, True)


class mutex:
    def __init__(self, name: str) -> None:
        self.path = RUN / "locks" / f"{name}.lock"

    def __enter__(self):
        while True:
            self.f = _try_lock(self.path)
            if self.f is not None:
                return self
            time.sleep(0.5)

    def __exit__(self, *a):
        try:
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.f.close()


def run(a) -> int:
    try:
        reap()
    except OSError:
        pass
    f, i, waited, free0, held = acquire_slot(a.slots, a.mb, a.name)
    env = dict(os.environ)
    t = str(a.threads)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "TORCH_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        env[k] = t
    env["AI_TRADER_GOVERNOR_SLOT"] = f"{a.slots}{i}"
    env["AT_NO_POWER_THROTTLE"] = "1"  # ai_trader jobs opt out of EcoQoS throttling (10-66x slower, NNE 2026-12-05); priority stays below normal
    job = make_job(a.mb)
    t0 = time.time()
    gpid = os.getpid()
    log({"ts": t0, "event": "start", "name": a.name, "pool": a.slots, "slot": i, "mb": a.mb, "waited_s": waited, "cmd": a.cmd[:12], "gpid": gpid,
         "free_mb": free0, "reserved_mb": held})
    ender = EndOnce({"name": a.name, "slot": i, "gpid": gpid})
    cmd = list(a.cmd)
    exe = cmd[0] if ("/" in cmd[0] or "\\" in cmd[0]) and Path(cmd[0]).exists() else shutil.which(cmd[0])
    if exe is None:
        log({"ts": time.time(), "event": "error", "name": a.name, "slot": i, "error": f"not found: {cmd[0]}"})
        ender.end(rc=127, secs=0.0, peak_mb=0, cap_mb=a.mb)
        f.close()
        print(f"[governor] executable not found: {cmd[0]}", file=sys.stderr)
        return 127
    cmd[0] = str(Path(exe).resolve())
    try:
        p = subprocess.Popen(cmd, env=env)
    except OSError as e:
        log({"ts": time.time(), "event": "error", "name": a.name, "slot": i, "error": repr(e)})
        ender.end(rc="error", secs=round(time.time() - t0, 1), peak_mb=0, cap_mb=a.mb)
        f.close()
        raise
    h = k32.OpenProcess(PROCESS_ALL_ACCESS, False, p.pid)
    k32.AssignProcessToJobObject(job, h)
    install_kill_handlers(ender, t0)
    while True:                       # poll so a signal handler runs within a second (a bare wait() can block it on Windows)
        try:
            rc = p.wait(timeout=1.0)
            break
        except subprocess.TimeoutExpired:
            continue
    peak = job_peak_mb(job)
    ender.end(rc=rc, secs=round(time.time() - t0, 1), peak_mb=peak, cap_mb=a.mb)
    if peak >= a.mb * 0.98:
        print(f"[governor] {a.name}: hit the {a.mb} MB cap (peak {peak} MB); allocations past it fail. Use less data per step or ask for more.", file=sys.stderr)
    k32.CloseHandle(h)
    k32.CloseHandle(job)
    f.close()
    return rc


def status() -> None:
    try:
        for r in reap():
            print(f"reaped: {r['name']} (slot {r['slot']}, governor pid {r['gpid']}) logged as killed")
    except OSError:
        pass
    held = sum(int(r["mb"]) for r in load_reservations(time.time()))
    print(f"free RAM {free_mb()} MB (headroom kept {HEADROOM_MB} MB; reserved for jobs admitted in the last {RESERVE_S:.0f} s: {held} MB)")
    for pool, n in SLOTS.items():
        busy = []
        for i in range(n):
            g = _try_lock(RUN / "slots" / f"{pool}{i}.lock")
            if g is None:
                busy.append(i)
            else:
                g.close()
        print(f"{pool}: {len(busy)}/{n} busy {busy}")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mb", type=int, default=1000)
    r.add_argument("--slots", choices=list(SLOTS), default="heavy")
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--name", default="agent")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    lk = sub.add_parser("lock")
    lk.add_argument("lockname")
    lk.add_argument("cmd", nargs=argparse.REMAINDER)
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd_name == "status":
        status()
        return 0
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("missing command after --")
    a.cmd = cmd
    if a.cmd_name == "run":
        if a.mb > 4000 or a.threads > 4:
            ap.error("one job may use at most 4000 MB and 4 threads")
        return run(a)
    exe = shutil.which(cmd[0]) or cmd[0]
    cmd[0] = str(Path(exe).resolve()) if Path(exe).exists() else exe
    with mutex(a.lockname):
        return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
