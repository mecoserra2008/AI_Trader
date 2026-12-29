"""Pre-push check for agent commits (META3 proposed process rule P1).

A candidate commit NEW, built with commit-tree on BASE (a freshly fetched origin/main), passes when
  1. every path it changes is in the agent's declared list (--allow), and
  2. every shared append-only file it changes (--append-only) is BASE's blob plus new bytes at the end.

    .venv/Scripts/python.exe -m ai_trader.research.meta3.gitguard --base <sha> --new <sha> \\
        --allow research/reports/x.md src/... --append-only research/diary/2026-12-29.md research/diary/index.jsonl
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from .common import ROOT


def append_only_ok(old: bytes, new: bytes) -> bool:
    """True iff NEW keeps OLD byte for byte as its prefix (nothing rewritten, reordered or dropped)."""
    return new.startswith(old)


def outside_allowed(changed: list[str], allow: list[str]) -> list[str]:
    """Changed paths not covered by the allow list (an entry ending in '/' covers a directory)."""
    def ok(p: str) -> bool:
        return any(p == a or (a.endswith("/") and p.startswith(a)) for a in allow)
    return sorted(p for p in changed if not ok(p))


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def _blob(rev: str, path: str) -> bytes:
    r = subprocess.run(["git", "cat-file", "-p", f"{rev}:{path}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else b""


def check(base: str, new: str, allow: list[str], append_only: list[str]) -> dict:
    changed = [p for p in _git("diff", "--name-only", base, new).decode().splitlines() if p]
    bad_paths = outside_allowed(changed, allow + append_only)
    bad_append = [p for p in append_only if p in changed and not append_only_ok(_blob(base, p), _blob(new, p))]
    parent = _git("rev-parse", f"{new}^").decode().strip()
    base_full = _git("rev-parse", base).decode().strip()
    return {"changed": changed, "outside_allowed": bad_paths, "append_only_violations": bad_append,
            "parent_is_base": parent == base_full, "ok": not bad_paths and not bad_append and parent == base_full}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--allow", nargs="*", default=[])
    ap.add_argument("--append-only", nargs="*", default=[])
    a = ap.parse_args(argv)
    res = check(a.base, a.new, a.allow, a.append_only)
    for k, v in res.items():
        print(f"{k}: {v}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
