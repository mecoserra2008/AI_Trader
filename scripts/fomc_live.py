"""Launch the FOMC live pipeline as a detached process (research only, no orders). See docs/FOMC_LIVE.md.

  python scripts/fomc_live.py live --date 20270127 --prev 20261209 [--prev-sep 20261209] [--qa-start-s N] [...]
        Fed live stream + prices + statement poll (+ SEP at Mar/Jun/Sep/Dec meetings) for that meeting.
        Times default to the Fed's 14:00 ET statement / 14:30 ET presser / 16:15 ET stop, converted to UTC with DST.
        Output: data/research/fomc_live/<YYYY-MM-DD>/. Extra args pass through to the pipeline.
  python scripts/fomc_live.py replay <file> [args]   # replay test into data/research/fomc_live/replay_out/
  python scripts/fomc_live.py push [run_dir] [--now ISO]  # artifact docs -> <run_dir>/push/ (now, tick, notes, summary)
  python scripts/fomc_live.py sep <YYYYMMDD> [out_dir]    # fetch + parse + diff the SEP now (sep.json)
  python scripts/fomc_live.py stop [--date YYYYMMDD]      # kill the PID we started (and its ffmpeg child)

PID -> logs/run/fomc_live.pid, log -> logs/fomc_live_<date>.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
PID = ROOT / "logs" / "run" / "fomc_live.pid"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1",
           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")


def spawn(module: str, args: list[str], log: Path, pidfile: Path | None):
    log.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    p = subprocess.Popen([PY, "-m", module, *args], cwd=str(ROOT), env=ENV,
                         stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    if pidfile:
        pidfile.parent.mkdir(parents=True, exist_ok=True)
        pidfile.write_text(str(p.pid))
    print(p.pid)


def et_to_utc(date: str, hhmm: str) -> str:
    """Wall-clock New York time on the meeting date -> ISO UTC (handles EST/EDT)."""
    h, m = (int(x) for x in hhmm.split(":"))
    d = datetime.strptime(date, "%Y%m%d").date()
    return datetime.combine(d, time(h, m), ZoneInfo("America/New_York")).astimezone(timezone.utc).isoformat()


def live(argv: list[str]):
    ap = argparse.ArgumentParser(prog="fomc_live.py live")
    ap.add_argument("--date", required=True, help="meeting (statement) date YYYYMMDD")
    ap.add_argument("--prev", required=True, help="previous meeting date YYYYMMDD (statement diff base)")
    ap.add_argument("--prev-sep", default=None, help="previous SEP meeting YYYYMMDD (fallback SEP diff base)")
    ap.add_argument("--statement-et", default="14:00")
    ap.add_argument("--presser-et", default="14:30")
    ap.add_argument("--stop-et", default="16:15")
    a, extra = ap.parse_known_args(argv)
    st = datetime.fromisoformat(et_to_utc(a.date, a.statement_et))
    out = ROOT / "data" / "research" / "fomc_live" / f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:]}"
    args = ["--source", "live", "--prices", "--out", str(out), "--statement-date", a.date, "--prev-statement-date", a.prev,
            "--statement-from", (st - timedelta(minutes=1)).isoformat(),  # start polling 1 min early
            "--t0", et_to_utc(a.date, a.presser_et), "--stop-at", et_to_utc(a.date, a.stop_et)]
    if a.prev_sep:
        args += ["--prev-sep-date", a.prev_sep]
    spawn("ai_trader.research.fomc_live.pipeline", args + extra, ROOT / "logs" / f"fomc_live_{a.date}.log", PID)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    rest = sys.argv[2:]
    if cmd == "live":
        live(rest)
    elif cmd == "replay":
        out = ROOT / "data" / "research" / "fomc_live" / "replay_out"
        spawn("ai_trader.research.fomc_live.pipeline", ["--source", "replay", "--input", rest[0], "--out", str(out), *rest[1:]],
              ROOT / "logs" / "fomc_live_replay.log", ROOT / "logs" / "run" / "fomc_live_replay.pid")
    elif cmd == "push":
        subprocess.run([PY, "-m", "ai_trader.research.fomc_live.push", *rest], cwd=str(ROOT), env=ENV, check=False)
    elif cmd == "sep":
        subprocess.run([PY, "-m", "ai_trader.research.fomc_live.sep", *rest], cwd=str(ROOT), env=ENV, check=False)
    elif cmd == "stop":
        pid = PID.read_text().strip()
        subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], check=False)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
