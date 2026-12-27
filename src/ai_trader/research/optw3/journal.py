"""OPTW3 diary / result writers that also keep a private copy of every row they append (data/research/optw3/), so the commit
can rebuild the shared append-only files as HEAD blob + exactly our lines (the repo's temp-index commit rule)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "optw3"


def diary(kind: str, title: str, body: str, tags=(), hyps=()) -> dict:
    from ai_trader.research import diary as DY

    row = DY.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "diary_rows.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str = "", data: str = "") -> dict:
    from ai_trader.research import hypotheses as HY

    row = HY.record(hid, segment, verdict, metrics, note=note, data=data)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "result_rows.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


def md_of(row: dict) -> str:
    """The exact markdown diary.entry wrote for this row (same format code)."""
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
