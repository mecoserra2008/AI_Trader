"""Write a diary entry through ai_trader.research.diary.entry and keep a copy of exactly what this agent appended (so the
shared append-only diary files can be committed as HEAD blob + our lines only).

    python -m ai_trader.research.compb.diarylog <kind> "<title>" "<body>" [--tags a,b] [--hyp H-1,H-2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_trader.research.diary import entry

MINE = Path(__file__).resolve().parents[4] / "data" / "research" / "compb" / "diary_mine"


def add(kind: str, title: str, body: str, tags=(), hyp=()) -> dict:
    row = entry(kind, title, body, tags=tags, hypotheses=hyp)
    day = row["ts"][:10]
    MINE.mkdir(parents=True, exist_ok=True)
    meta = " · ".join(x for x in (", ".join(tags), ", ".join(hyp)) if x)
    txt = f"## {row['ts'][11:16]} UTC [{kind}] {title}\n" + (f"_{meta}_\n" if meta else "") + f"\n{body.strip()}\n\n\n"
    with (MINE / f"{day}.md").open("a", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    with (MINE / "index.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("title")
    ap.add_argument("body")
    ap.add_argument("--tags", default="")
    ap.add_argument("--hyp", default="")
    a = ap.parse_args()
    add(a.kind, a.title, a.body, tuple(x for x in a.tags.split(",") if x), tuple(x for x in a.hyp.split(",") if x))
