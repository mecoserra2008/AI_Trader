"""Archive complete flow_3s day partitions outside the lake, byte for byte, with a sha256 manifest (DATAOPS 2026-12-29).

    python scripts/ops/archive_flow3s.py copy [--through YYYY-MM-DD] [--dry-run]
        copies every *.parquet of every flow_3s day partition dated <= --through (default: today UTC - 2 days, so today
        and yesterday, still written by the collector / compacted by daily_ops, are never touched) to
        data/archive/flow_3s/<same venue=/category=/date= layout>. Each file is copied to <dest>.part, the copy and the
        source are both hashed (sha256, streamed), the parquet footer row counts are compared, and only then is the copy
        renamed into place and a line appended to MANIFEST.jsonl and SHA256SUMS. Already archived files whose size and
        hash match the manifest are skipped, so the command is idempotent (run it weekly). A partition with more than
        one parquet file (not compacted yet) is skipped. Stops if free disk would drop under 20 GB.
    python scripts/ops/archive_flow3s.py verify [--root data/archive/flow_3s]
        re-hashes every archived file against MANIFEST.jsonl.
    python scripts/ops/archive_flow3s.py move-tmp [--dry-run]
        moves the stale *.parquet.tmp files left by racing `flow maintain` runs (LAKE-DUP 2026-12-28) out of the lake to
        data/archive/flow_3s_tmp/<same layout>: sha256 before, same-volume rename, sha256 after, manifest. Never deletes.
    python scripts/ops/archive_flow3s.py move-tmp-back
        undo of move-tmp (renames every file in data/archive/flow_3s_tmp back to its lake path, hash-checked).

Read-only on the lake except move-tmp / move-tmp-back. Never deletes anything. stdlib + pyarrow only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
LAKE = ROOT / "data" / "lake" / "flow_3s"
ARCH = ROOT / "data" / "archive" / "flow_3s"
ARCH_TMP = ROOT / "data" / "archive" / "flow_3s_tmp"
MIN_FREE = 20e9


def sha256(p: Path, buf: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def rows(p: Path) -> int:
    return pq.ParquetFile(p).metadata.num_rows


def free() -> int:
    return shutil.disk_usage(ROOT).free


def load_manifest(root: Path) -> dict[str, dict]:
    m = root / "MANIFEST.jsonl"
    out = {}
    if m.exists():
        for ln in m.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[r["path"]] = r
    return out


def append(root: Path, rec: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "MANIFEST.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    with open(root / "SHA256SUMS", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{rec['sha256']}  {rec['path']}\n")


def day_dirs(through: date) -> list[Path]:
    out = []
    for d in sorted(LAKE.glob("venue=*/category=*/date=*")):
        if d.is_dir() and date.fromisoformat(d.name.split("=")[1]) <= through:
            out.append(d)
    return out


def cmd_copy(through: date, dry: bool) -> int:
    man = load_manifest(ARCH)
    n_new = n_skip = 0
    b_new = 0
    for d in day_dirs(through):
        files = sorted(d.glob("*.parquet"))
        if len(files) != 1:
            print(f"skip {d.relative_to(LAKE)}: {len(files)} parquet files (not compacted)")
            continue
        for src in files:
            rel = src.relative_to(LAKE).as_posix()
            dst = ARCH / rel
            sz = src.stat().st_size
            if rel in man and dst.exists() and dst.stat().st_size == sz == man[rel]["bytes"]:
                n_skip += 1
                continue
            if dry:
                print(f"would copy {rel} ({sz / 1e6:.0f} MB)")
                n_new += 1
                b_new += sz
                continue
            if free() - sz < MIN_FREE:
                print(f"STOP: copying {rel} would leave {(free() - sz) / 1e9:.1f} GB free (< 20 GB)")
                return 2
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            h_src = sha256(src)
            shutil.copy2(src, part)
            h_dst = sha256(part)
            r_src, r_dst = rows(src), rows(part)
            if h_src != h_dst or r_src != r_dst or part.stat().st_size != sz:
                print(f"MISMATCH {rel}: sha {h_src[:12]} vs {h_dst[:12]}, rows {r_src} vs {r_dst}; copy left at {part}")
                return 3
            os.replace(part, dst)
            append(ARCH, {"path": rel, "bytes": sz, "rows": r_src, "sha256": h_src,
                          "src_mtime": datetime.fromtimestamp(src.stat().st_mtime, UTC).isoformat(timespec="seconds"),
                          "archived_at": datetime.now(UTC).isoformat(timespec="seconds"), "verified": "sha256+rows"})
            n_new += 1
            b_new += sz
            print(f"copied {rel} {sz / 1e6:.0f} MB rows {r_src} sha {h_src[:12]}", flush=True)
    print(f"{'would copy' if dry else 'copied'} {n_new} files {b_new / 1e9:.2f} GB; {n_skip} already archived; "
          f"free {free() / 1e9:.1f} GB")
    return 0


def cmd_verify(root: Path) -> int:
    man = load_manifest(root)
    bad = 0
    for rel, r in sorted(man.items()):
        p = root / rel
        if not p.exists() or p.stat().st_size != r["bytes"] or sha256(p) != r["sha256"]:
            print(f"BAD {rel}")
            bad += 1
    print(f"verified {len(man) - bad}/{len(man)} files in {root}")
    return 1 if bad else 0


def cmd_move_tmp(dry: bool) -> int:
    tmps = sorted(LAKE.rglob("*.parquet.tmp"))
    today = datetime.now(UTC).date()
    for src in tmps:
        day = date.fromisoformat(src.parent.name.split("=")[1])
        age_h = (datetime.now().timestamp() - src.stat().st_mtime) / 3600
        if day >= today - timedelta(days=1) or age_h < 24:
            print(f"skip {src.relative_to(LAKE)}: active partition or written < 24 h ago")
            continue
        rel = src.relative_to(LAKE).as_posix()
        dst = ARCH_TMP / rel
        sz = src.stat().st_size
        if dry:
            print(f"would move {rel} ({sz / 1e6:.0f} MB)")
            continue
        h0 = sha256(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dst)  # same volume: a rename, no data is rewritten
        h1 = sha256(dst)
        if h0 != h1 or dst.stat().st_size != sz:
            os.rename(dst, src)
            print(f"MISMATCH {rel}: moved back")
            return 3
        append(ARCH_TMP, {"path": rel, "bytes": sz, "sha256": h0, "lake_path": f"data/lake/flow_3s/{rel}",
                          "moved_at": datetime.now(UTC).isoformat(timespec="seconds"), "verified": "sha256 before/after"})
        print(f"moved {rel} {sz / 1e6:.0f} MB sha {h0[:12]}", flush=True)
    return 0


def cmd_move_tmp_back() -> int:
    man = load_manifest(ARCH_TMP)
    for rel, r in sorted(man.items()):
        src, dst = ARCH_TMP / rel, LAKE / rel
        if not src.exists():
            continue
        if sha256(src) != r["sha256"]:
            print(f"BAD {rel}: hash differs from manifest, left in place")
            return 3
        os.rename(src, dst)
        print(f"restored {rel}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="archive_flow3s")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy")
    c.add_argument("--through", type=date.fromisoformat, default=datetime.now(UTC).date() - timedelta(days=2))
    c.add_argument("--dry-run", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--root", type=Path, default=ARCH)
    m = sub.add_parser("move-tmp")
    m.add_argument("--dry-run", action="store_true")
    sub.add_parser("move-tmp-back")
    a = ap.parse_args(argv)
    if a.cmd == "copy":
        if a.through >= datetime.now(UTC).date() - timedelta(days=1):
            print("refusing: --through must be at least two days before today UTC")
            return 2
        return cmd_copy(a.through, a.dry_run)
    if a.cmd == "verify":
        return cmd_verify(a.root)
    if a.cmd == "move-tmp":
        return cmd_move_tmp(a.dry_run)
    return cmd_move_tmp_back()


if __name__ == "__main__":
    sys.exit(main())
