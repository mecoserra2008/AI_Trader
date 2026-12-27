"""STRANGE1 journal helpers: diary entries and result rows written through the project APIs, with the exact appended bytes
captured under data/research/strange1/append/ so commits can be built as HEAD blob + own lines (shared append-only files).

    python -m ai_trader.research.strange1.journal diary <kind> <title> <body-file> [hyp,hyp]
"""

from __future__ import annotations

import sys
from pathlib import Path

from ai_trader.research import diary as DI
from ai_trader.research import hypotheses as HY
from ai_trader.research.strange1.common import OUT, ROOT

APP = OUT / "append"


def _capture(path: Path, before: int) -> None:
    data = path.read_bytes()[before:]
    rel = path.relative_to(ROOT).as_posix()
    APP.mkdir(parents=True, exist_ok=True)
    with (APP / rel.replace("/", "__")).open("ab") as f:
        f.write(data)


def _size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def diary(kind: str, title: str, body: str, hyps=(), tags=("STRANGE1",)) -> dict:
    from datetime import UTC, datetime

    d = ROOT / "research" / "diary"
    md0 = d / f"{datetime.now(UTC):%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    b_md, b_ix = _size(md0), _size(ix)
    row = DI.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    md = d / f"{row['ts'][:10]}.md"
    _capture(md, b_md if md == md0 else 0)
    _capture(ix, b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str = "", data: str = "") -> dict:
    p = ROOT / "research" / "hypotheses_results.jsonl"
    b = _size(p)
    row = HY.record(hid, segment, verdict, metrics, note=note, data=data)
    _capture(p, b)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "diary":
        hy = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else []
        print(diary(sys.argv[2], sys.argv[3], Path(sys.argv[4]).read_text(encoding="utf-8"), hy)["ts"])
