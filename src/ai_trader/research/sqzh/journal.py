"""SQZH diary helper: writes through ai_trader.research.diary.entry and keeps a copy of each row in
data/research/sqzh/diary_rows.jsonl, so the commit can append exactly these entries to the HEAD blobs of the shared diary
files (other agents write to the same files).

    .venv/Scripts/python.exe -m ai_trader.research.sqzh.journal <kind> "<title>" "<body>" [H-ids comma-separated]
"""

from __future__ import annotations

import json
import sys

from ai_trader.research import diary
from ai_trader.research.sqzh import common as C


def add(kind: str, title: str, body: str, hyps=(), tags=("SQZH",)) -> dict:
    row = diary.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    C.OUT.mkdir(parents=True, exist_ok=True)
    with C.guard(C.OUT / "diary_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row


def md_chunk(row: dict) -> str:
    """The exact markdown diary.entry appended for this row (without the file header)."""
    from datetime import datetime

    ts = datetime.fromisoformat(row["ts"])
    meta = " · ".join(x for x in (", ".join(row["tags"]), ", ".join(row["hypotheses"])) if x)
    s = f"## {ts:%H:%M} UTC [{row['kind']}] {row['title']}\n"
    if meta:
        s += f"_{meta}_\n"
    s += f"\n{row['body'].strip()}\n"
    for link in row.get("links", []):
        s += f"\n- {link}"
    return s + "\n\n"


if __name__ == "__main__":
    a = sys.argv[1:]
    add(a[0], a[1], a[2], hyps=a[3].split(",") if len(a) > 3 and a[3] else ())
