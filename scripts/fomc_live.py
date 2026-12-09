"""Launch the FOMC live pipeline as a detached process (research only, no orders).

  python scripts/fomc_live.py live            # Fed live stream, prices, statement poll; auto-stop 21:15 UTC
  python scripts/fomc_live.py replay <file>   # replay test into data/research/fomc_live/replay_out/
  python scripts/fomc_live.py stop            # kill the PID we started (and its ffmpeg child)

PID -> logs/run/fomc_live.pid, log -> logs/fomc_live_20261209.log
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
PID = ROOT / "logs" / "run" / "fomc_live.pid"
LOG = ROOT / "logs" / "fomc_live_20261209.log"


def spawn(args: list[str], log: Path, pidfile: Path | None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    log.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    p = subprocess.Popen([PY, "-m", "ai_trader.research.fomc_live.pipeline", *args], cwd=str(ROOT), env=env,
                         stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    if pidfile:
        pidfile.parent.mkdir(parents=True, exist_ok=True)
        pidfile.write_text(str(p.pid))
    print(p.pid)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "live"
    if cmd == "live":
        extra = sys.argv[2:]
        spawn(["--source", "live", "--prices", "--statement-date", "20261209", "--prev-statement-date", "20261028",
               "--stop-at", "2026-12-09T21:15:00+00:00", "--t0", "2026-12-09T19:30:00+00:00", *extra], LOG, PID)
    elif cmd == "replay":
        out = ROOT / "data" / "research" / "fomc_live" / "replay_out"
        spawn(["--source", "replay", "--input", sys.argv[2], "--out", str(out), *sys.argv[3:]],
              ROOT / "logs" / "fomc_live_replay.log", ROOT / "logs" / "run" / "fomc_live_replay.pid")
    elif cmd == "stop":
        pid = PID.read_text().strip()
        subprocess.run(["taskkill", "/PID", pid, "/T", "/F"])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
