"""Free-disk guard for the research extractors (DCHK-9 D-DISK-1, 2026-12-29).

The stoptail extractor's rule, as a reusable check: a job may write only while the data drive keeps at least
FLOOR_BYTES (20 GB) free after the job's own expected write (`reserve`, default 1 GB, stoptail.extract.free_ok's default).
When the check fails the caller writes nothing, prints one `### WARN <ts> free disk ...` line (the loop log picks it up;
ops.liveness reads disk-stop lines as AMBER) and exits with DISK_EXIT (3, the code stoptail.extract uses for a disk stop).

Read-only: it measures free space and never deletes, moves or writes anything.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FLOOR_BYTES = 20e9             # = stoptail.common.MIN_FREE_BYTES
RESERVE_BYTES = 1e9            # = stoptail.extract.free_ok's default `extra`
DISK_EXIT = 3                  # = stoptail.extract.main's exit code for a disk stop


def data_drive(root: Path | None = None) -> Path:
    """The folder whose drive holds data/ (data/ itself when it exists, else the repo root)."""
    root = Path(root or ROOT)
    d = root / "data"
    return d if d.exists() else root


def free_bytes(path: Path | None = None) -> int:
    return int(shutil.disk_usage(path or data_drive()).free)


@dataclass(frozen=True)
class DiskCheck:
    ok: bool
    free: float
    floor: float
    reserve: float

    def warn_line(self, what: str, now: datetime | None = None) -> str:
        ts = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
        return (f"### WARN {ts} free disk {self.free / 1e9:.1f} GB < {(self.floor + self.reserve) / 1e9:.1f} GB "
                f"({self.floor / 1e9:.0f} GB floor + {self.reserve / 1e9:.1f} GB reserve): {what} not run, nothing written "
                f"(exit {DISK_EXIT})")


def check(reserve: float = RESERVE_BYTES, floor: float = FLOOR_BYTES, free: float | None = None, path: Path | None = None) -> DiskCheck:
    """ok iff free - reserve >= floor (stoptail.extract.free_ok)."""
    f = float(free_bytes(path) if free is None else free)
    return DiskCheck(ok=f - reserve >= floor, free=f, floor=float(floor), reserve=float(reserve))


__all__ = ["DISK_EXIT", "FLOOR_BYTES", "RESERVE_BYTES", "DiskCheck", "check", "data_drive", "free_bytes"]
