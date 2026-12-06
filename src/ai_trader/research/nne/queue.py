"""Light job queue for NNE generation 1 (stdlib only, so the waiting process holds almost no RAM): runs each job in its
own governor process (fresh memory, 1,000 MB cap, 2 threads, light slot), skips finished jobs, retries once.

    uv run python -m ai_trader.research.nne.queue <job> [<job> ...]
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CK = ROOT / "data" / "research" / "nne" / "cache" / "gen1"
REG = ROOT / "research" / "programs" / "nne" / "trials.jsonl"
K = 5


def done(job: str) -> bool:
    if not all((CK / job / f"fold{k}.npz").is_file() for k in range(K)):
        return False
    if not REG.is_file():
        return False
    for line in REG.read_text(encoding="utf-8").splitlines():
        if line.strip() and json.loads(line).get("config", {}).get("job") == job:
            return True
    return False


def main(jobs: list[str], mb: int = 1000) -> None:
    gov = [sys.executable, str(ROOT / "scripts" / "ops" / "governor.py"), "run", "--mb", str(mb), "--slots", "light",
           "--threads", "2", "--name", "nne", "--"]
    import os

    for j in jobs:
        if done(j):
            continue
        lock = ROOT / "data" / "research" / "nne" / "logs" / f"{j}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:  # one lane per job: a second queue skips a job another lane is running
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            print(json.dumps({"job": j, "skipped": "locked by another lane"}), flush=True)
            continue
        log = ROOT / "data" / "research" / "nne" / "logs" / f"{j}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):
            with log.open("a", encoding="utf-8") as fh:
                r = subprocess.run([*gov, "uv", "run", "python", "-m", "ai_trader.research.nne.gen1", "run", j], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=ROOT)
            print(json.dumps({"job": j, "attempt": attempt, "rc": r.returncode, "done": done(j)}), flush=True)
            if r.returncode == 0:
                break
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:])
