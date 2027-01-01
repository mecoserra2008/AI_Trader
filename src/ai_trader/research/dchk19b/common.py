"""DCHK19 part 2 shared pieces (IDEATION-19 2026-12-30h, check bundle DCHK19, section 7 row 8; registered ead698b, ledger
a8b0ce8): guarded writes, origin's registry, and the captured appends to the shared files.

Id (descriptive exact check, no prior, no trial count): D-KNOWNTS-RERUN.

Inputs are read only: the lake (through storage.Lake.read_asof, wrapped in this process only), the frozen programmes'
inputs and outputs (data/research/untested1, feedqa, dbtfund, ecmdtw) and DCHK18's write-time method
(research.cryup.dchk_knownts, imported). Outputs go to data/research/dchk19b/ (guarded, < 20 MB). The frozen programmes'
code, storage, config/, crates/, desk code, scripts/ops, the engine, gates and pinned functions are imported at most, never
edited. No process is started or stopped, no exchange call, no download.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "dchk19b"
CAP = OUT / "append"
PROGRAMME = "DCHK19"
VERSION = "dchk19b.v1"
REGISTERED = "ead698b"
LEDGER_COMMIT = "a8b0ce8"
HID = "D-KNOWNTS-RERUN"
FAMILY = "DESKAUD"          # ledger family FORECAST (ledger.family_of on origin)
REPORT = "research/reports/dchk19b_2027-01-01.md"
FORBIDDEN = ("/data/lake",)
LIVE0 = int(datetime(2026, 11, 15, tzinfo=UTC).timestamp() * 1000)
LATE_MIN = 60.0
MODES = ("B", "W", "D")


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), "[dchk19b]", *a, flush=True)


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
    if hasattr(x, "tolist"):
        return jsonable(x.tolist())
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/dchk19b" not in s or any(f in s + "/" for f in FORBIDDEN):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/dchk19b/ only)")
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


def origin_text(rel: str, rev: str = "origin/main") -> str:
    return git("show", f"{rev}:{rel}")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def origin_rows(ids, rev: str = "origin/main") -> list[dict]:
    ids = set(ids)
    out = []
    for line in origin_text("research/hypotheses_results.jsonl", rev).splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("id") in ids:
                out.append(r)
    return out


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(HID,), tags=("DCHK19",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    existed = md.exists()
    s_md = md.stat().st_size if existed else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    hdr = b_md.startswith(b"# Diary")
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or (hdr and existed):
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """One pooled descriptive row through hypotheses.record (registry patched in memory to origin's); the line is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable({"charter": "v4", "programme": PROGRAMME, "part": 2, "version": VERSION, "registered_commit": REGISTERED,
                  "ledger_commit": LEDGER_COMMIT, "result": "descriptive", "n_trials_counted": False, "tier3a": False,
                  "tier3a_eligible": False, **metrics})
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(HID, "pooled", "inconclusive", m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
