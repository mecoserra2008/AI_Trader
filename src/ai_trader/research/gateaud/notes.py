"""GATEAUD bookkeeping: diary entries and result rows written through the house functions, with an exact copy of the
bytes each call appended kept under data/research/gateaud/appends/ so that the commit can stage origin's blob plus only
GATEAUD's own lines (AC-1: never the working-tree copy of a shared file)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import common as C

APP = C.OUT / "appends"


def _add(name: str, text: str) -> None:
    APP.mkdir(parents=True, exist_ok=True)
    with (APP / name).open("a", encoding="utf-8", newline="\n") as f:
        f.write(text)


def diary(kind: str, title: str, body: str, *, hyps=(), tags=("GATEAUD",), links=()) -> dict:
    from ai_trader.research.diary import entry

    row = entry(kind, title, body, tags=tags, hypotheses=hyps, links=links)
    day = row["ts"][:10]
    meta = " · ".join(x for x in (", ".join(row["tags"]), ", ".join(row["hypotheses"])) if x)
    md = f"## {row['ts'][11:16]} UTC [{kind}] {title}\n" + (f"_{meta}_\n" if meta else "") + f"\n{body.strip()}\n"
    for link in links:
        md += f"\n- {link}"
    md += "\n\n"
    _add(f"diary_{day}.md", md)
    _add("index.jsonl", json.dumps(row) + "\n")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str = "", data: str = "") -> dict:
    from ai_trader.research.hypotheses import record as rec

    row = rec(hid, segment, verdict, C.jsonable(metrics), note=note, data=data)
    _add("results.jsonl", json.dumps(row, default=float) + "\n")
    return row


def append_list(out: Path, base: str) -> list[str]:
    """Write commit.sh's append list (repo path TAB local file) for the pending appends; a diary day missing on `base`
    gets the '# Diary <day>' header first. Returns the repo paths."""
    rows, paths = [], []
    for f in sorted(APP.glob("diary_*.md")):
        day = f.stem[6:]
        p = f"research/diary/{day}.md"
        exists = subprocess.run(["git", "cat-file", "-e", f"{base}:{p}"], cwd=C.ROOT, capture_output=True).returncode == 0
        src = f
        if not exists:
            src = APP / f"_hdr_{day}.md"
            src.write_text(f"# Diary {day}\n\n" + f.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        rows.append(f"{p}\t{src}")
        paths.append(p)
    for name, p in (("index.jsonl", "research/diary/index.jsonl"), ("results.jsonl", "research/hypotheses_results.jsonl")):
        if (APP / name).is_file():
            rows.append(f"{p}\t{APP / name}")
            paths.append(p)
    out.write_text("".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")
    return paths


def mark_committed(tag: str) -> None:
    """Move the pending appends to appends/committed_<tag>/ after a successful push."""
    d = APP / f"committed_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    for f in APP.glob("*.*"):
        if f.is_file():
            f.replace(d / f.name)
