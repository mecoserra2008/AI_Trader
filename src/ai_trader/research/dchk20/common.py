"""DCHK20 shared pieces (IDEATION-20 2026-12-30i, check bundle DCHK20, section 7 rows 6, 9, 10; registered 80e7887,
ledger in the result commit): guarded writes, origin's registry, and the captured appends to the shared files.

Ids (descriptive exact checks, no prior, no trial count): D-OPTFIT-SRC, D-TSTOP-CENSUS, D-HARSPLIT-CENSUS.

Inputs are read only: data/sessions, data/journal, data/exec (JSON / JSON-lines scans), research/desk snapshots, the lake
(file listing and timestamp reads), the derived option panels data/research/optrel, o6fomc, optw2, svix, opx/raw and
deribit_ticks (polars reads, file sha256). The irreplaceable option history data/research/options* is not opened. Outputs
go to data/research/dchk20/ (guarded, < 20 MB). config/, crates/, src/ai_trader/desk/, src/ai_trader/tools/,
src/ai_trader/agent/, desk loops, the engine, gates and pinned functions are imported at most, never edited. No process is
started or stopped, no exchange call, no download.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "dchk20"
CAP = OUT / "append"
PROGRAMME = "DCHK20"
VERSION = "dchk20.v1"
REGISTERED = "80e7887"
LEDGER_COMMIT = "same commit as the result rows"
IDS = ("D-OPTFIT-SRC", "D-TSTOP-CENSUS", "D-HARSPLIT-CENSUS")
FAMILY = "DESKAUD"          # ledger family FORECAST (ledger.family_of on origin)
REPORT = "research/reports/dchk20_2026-12-30.md"
FORBIDDEN = ("/data/lake", "/research/desk", "/data/research/options/", "/data/research/options_eth", "/data/sessions", "/data/journal", "/data/exec")


def log(*a) -> None:
    print("[dchk20]", *a, flush=True)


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
    if "/data/research/dchk20" not in s or any(f in s + "/" for f in FORBIDDEN):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/dchk20/ only)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:          # read only
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8", "replace")


def origin_text(rel: str, rev: str = "origin/main") -> str:
    return git("show", f"{rev}:{rel}")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("DCHK20",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob."""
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
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """One pooled descriptive row through hypotheses.record (registry patched in memory to origin's); the line is captured."""
    from ai_trader.research import hypotheses as H

    if hid not in IDS:
        raise ValueError(hid)
    m = jsonable({"charter": "v4", "programme": PROGRAMME, "version": VERSION, "registered_commit": REGISTERED,
                  "ledger_commit": LEDGER_COMMIT, "result": "descriptive", "n_trials_counted": False, "tier3a": False,
                  "tier3a_eligible": False, **metrics})
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, "pooled", "inconclusive", m, note=note, data=data)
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
