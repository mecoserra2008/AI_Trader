"""LOOPH shared pieces (IDEATION-20 2026-12-30i, section 7 row 11 and item 9): guarded writes, origin's registry, and the
captured appends to the shared files.

Ids: D-LOOPH-REPLAY (descriptive exact check, registered 6b0c8d2 before the replay was computed) and AUD-LOOPH-F (forward
audit of the frozen detector, 2027-01-04 .. 2027-03-31).

Inputs are read only: research/desk snapshots (one slot at a time; account.json is never opened) and logs/ (one log at a
time, streamed). Outputs go to data/research/looph/ (guarded, < 20 MB). config/, crates/, src/ai_trader/desk/, scripts/ops/,
desk loops, the engine, gates and pinned functions are imported at most, never edited. No process is started or stopped, no
exchange call, no download.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "looph"
CAP = OUT / "append"
PROGRAMME = "LOOPH"
VERSION = "looph.v1"
REGISTERED = "6b0c8d2"
FAMILY = "DESKAUD"          # ledger family FORECAST (ledger.family_of on origin)
REPORT = "research/reports/looph_2026-12-31.md"
FORBIDDEN = ("/data/lake", "/research/desk", "/logs/")


def log(*a) -> None:
    print("[looph]", *a, flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, float):
        return None if not math.isfinite(x) else x
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return jsonable(x.item())
        except Exception:  # noqa: BLE001
            return str(x)
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/looph" not in s or any(f in s + "/" for f in FORBIDDEN):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/looph/ only)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8", "replace")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(git("show", f"{rev}:research/hypotheses.yaml")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LOOPH",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob.
    A file header written by entry() for a new day file is captured separately (header.<name>)."""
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
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.startswith(b"# Diary") and s_md == 0:
        head, _, rest = b_md.replace(b"\r\n", b"\n").partition(b"\n\n")
        _append(f"header.{md.name}", head + b"\n\n")
        b_md = rest
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, metrics: dict, note: str, data: str = "", registry: dict | None = None, verdict: str = "inconclusive") -> dict:
    """One pooled row through hypotheses.record (registry patched in memory to origin's); the written line is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable({"charter": "v4", "programme": PROGRAMME, "version": VERSION, "registered_commit": REGISTERED, "result": "descriptive",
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


def utc(s) -> datetime | None:
    if s is None:
        return None
    if isinstance(s, datetime):
        return s
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
