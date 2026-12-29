"""IDEATION-11 exact checks (block IDEATION11-D) and JANREP shared pieces: paths, the write guard (data/research/ideation11/
only), JSON helpers, captured appends to the shared research files (results, diary) for AC-1 commits.

Read-only on everything operational: data/lake, data/archive, data/live, data/journal, data/sessions, research/desk
archives, data/research inputs of other programmes. Nothing is downloaded, deleted, started or stopped; the exchange is
never called. Sessions, origin reads and lake helpers come from tfrisk.common (frozen there)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ai_trader.research.tfrisk.common import (  # noqa: F401  (re-exported)
    DAY,
    EXCLUDED,
    H1,
    MIN,
    NY,
    dt,
    duck,
    instruments,
    iso,
    jsonable,
    jsonl,
    ms,
    origin_text,
    q,
    read_json,
    session_of,
    tradfi_types,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "ideation11"
LAKE = ROOT / "data" / "lake"
ARCHIVE = ROOT / "data" / "archive"
VERSION = "ideation11.v1"
PROGRAMME = "IDEATION11"
AS_OF = ms(2026, 12, 29, 22)        # data cut of the exact checks (lake rows with known_ts < AS_OF)
CAP = OUT / "append"


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"IDEATION11 refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("IDEATION11",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    import yaml

    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m: dict[str, Any] = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
