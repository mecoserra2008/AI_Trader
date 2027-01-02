"""LOOPHYB shared pieces (IDEATION-23 2027-01-02b, section 7 row 12 and item 18): guarded writes, origin's registry and the
captured appends to the shared files.

Ids: D-LOOPH-HYB (descriptive exact check, registered 1412c34 before the hybrid-clock replay was computed) and
AUD-LOOPH-HYB-F (forward audit of LOOPH's frozen detector with the hybrid clock, 2027-01-04 .. 2027-03-31).

Inputs are read only: research/desk snapshots and logs/ (through looph.replay, imported), the Windows System event log
through loopw.wake (Get-WinEvent queries; nothing is cleared, written or reconfigured) and the data/research/loopw/evlog
snapshots (read, never written). Outputs go to data/research/loophyb/ (guarded, < 20 MB). looph's, loopw's and loopaw's code,
config/, crates/, src/ai_trader/desk/, scripts/ops/, desk loops, the engine and gates are imported at most, never edited.
No process is started or stopped, no exchange call, no download.
"""

from __future__ import annotations

import json
from pathlib import Path

from ai_trader.research.looph import common as LC

ROOT = LC.ROOT
OUT = ROOT / "data" / "research" / "loophyb"
CAP = OUT / "append"
PROGRAMME = "LOOPHYB"
VERSION = "loophyb.v1"
REGISTERED = "1412c34"
FAMILY = "DESKAUD"          # ledger family FORECAST (ledger.family_of)
REPORT = "research/reports/loophyb_2027-01-02.md"
FORBIDDEN = ("/data/lake", "/research/desk", "/logs/")

jsonable = LC.jsonable
utc = LC.utc
origin_registry = LC.origin_registry


def log(*a) -> None:
    print("[loophyb]", *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/loophyb" not in s or any(f in s + "/" for f in FORBIDDEN):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/loophyb/ only)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LOOPHYB",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob.
    A day-file header written by entry() is captured apart (header.<name>)."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read().replace(b"\r\n", b"\n")
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read().replace(b"\r\n", b"\n")
    if b_md.startswith(b"# Diary") and s_md == 0:
        head, _, rest = b_md.partition(b"\n\n")
        _append(f"header.{md.name}", head + b"\n\n")
        b_md = rest
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, metrics: dict, note: str, data: str = "", registry: dict | None = None, verdict: str = "inconclusive",
           registered: str = REGISTERED) -> dict:
    """One pooled row through hypotheses.record (registry patched in memory to origin's); the written line is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable({"charter": "v4", "programme": PROGRAMME, "version": VERSION, "registered_commit": registered, "result": "descriptive",
                  "n_trials_counted": False, "tier3a": False, "tier3a_eligible": False, **metrics})
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, "pooled", verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
