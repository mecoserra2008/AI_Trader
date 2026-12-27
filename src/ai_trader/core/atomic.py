"""Crash- and race-safe file writes for the forward loops (FEEDFIX, 2026-12-27).

Two failures seen in the hourly loops: a duplicated desk loop ran the same job twice at once (2026-12-11 / 12-12), and both
processes wrote through the SAME temp path (`<file>.tmp`) or rewrote the target in place, which left a parquet with a stray
trailing byte (fpt pred_2026-12-11, "must end with PAR1") and a JSONL with a torn fragment (biases history.jsonl).

    atomic_write_text(path, text)       # unique temp file in the same directory + fsync + os.replace
    atomic_write_bytes(path, data)
    atomic_write_parquet(df, path)      # same, and the temp file is read back (footer check) before the replace
    with run_lock(path) as got:         # exclusive non-blocking lock file; got is False when another process holds it
        if not got: return              # skip the pass instead of racing

os.replace is atomic on one volume (NTFS / POSIX), so a reader sees the old file or the new one, never a partial one, and a
killed writer leaves only an orphan `.<name>.<pid>.<rand>.tmp` behind (never the target).
"""

from __future__ import annotations

import contextlib
import os
import secrets
from collections.abc import Iterator
from pathlib import Path


def _tmp_for(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(path)
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_parquet(df, path: Path) -> None:
    """Write a polars DataFrame to parquet atomically; the temp file must read back with the same row count."""
    import polars as pl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(path)
    try:
        df.write_parquet(tmp)
        n = pl.scan_parquet(tmp).select(pl.len()).collect().item()
        if n != df.height:
            raise OSError(f"parquet read-back of {tmp.name}: {n} rows, wrote {df.height}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


@contextlib.contextmanager
def run_lock(path: Path) -> Iterator[bool]:
    """Exclusive, non-blocking, process-wide lock on `path` (created if missing). Yields True when held, False when another
    process holds it. The OS releases it if the holder dies, so a killed run never leaves a stale lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    got = False
    try:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                got = True
            except OSError:
                got = False
        else:
            import fcntl

            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = True
            except OSError:
                got = False
        yield got
    finally:
        if got:
            try:
                f.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        f.close()


__all__ = ["atomic_write_bytes", "atomic_write_parquet", "atomic_write_text", "run_lock"]
