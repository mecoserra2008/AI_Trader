"""DCHK6 shared pieces: paths, origin-file reads for the premise step (PS-1), jsonl loaders, output helpers."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "dchk6"
SESS = ROOT / "data" / "sessions"
LIVE_J = ROOT / "data" / "journal" / "live"
PAPER = ROOT / "data" / "exec" / "paper_book"
REG = "bc3870c"
SEED = 20261229


def utc_ms(x: int | float) -> datetime:
    return datetime.fromtimestamp(float(x) / 1000.0, tz=UTC)


def iso_ms(x: int | float | None) -> str | None:
    return None if x is None else utc_ms(x).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s: str) -> datetime:
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return jsonable(x.item())
        except (ValueError, AttributeError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(cid: str, obj: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{cid}.json"
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8")
    return p


def load_out(cid: str) -> dict:
    return json.loads((OUT / f"{cid}.json").read_text(encoding="utf-8"))


def jsonl(p: Path) -> Iterator[dict]:
    """Rows of a jsonl file; unparsable lines are skipped (counted by callers that care)."""
    if not p.is_file():
        return
    with p.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_json(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def live_rows(kind: str) -> Iterator[tuple[str, dict]]:
    """(day folder, row) for every data/journal/live/<day>/<kind>.jsonl row."""
    for d in sorted(LIVE_J.glob("*/")):
        for r in jsonl(d / f"{kind}.jsonl"):
            yield d.name, r


# ------------------------------------------------------------------------------------------------ premise step (PS-1)
def origin_text(path: str, ref: str = "origin/main") -> str:
    """A file's text at origin (never the working tree: working-tree copies of shared files can be stale)."""
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], capture_output=True, check=True)
    return r.stdout.decode("utf-8", errors="replace")


def origin_lines(path: str, ref: str = "origin/main") -> list[str]:
    return origin_text(path, ref).split("\n")


def cited(path: str, a: int, b: int, needles: list[str], ref: str = "origin/main") -> dict:
    """PS-1 for one cited range: does every needle occur in lines a..b (1-based, inclusive)? If not, where is it now?"""
    lines = origin_lines(path, ref)
    seg = "\n".join(lines[a - 1:b])
    out = {"cite": f"{path}:{a}-{b}" if b != a else f"{path}:{a}", "needles": {}}
    ok = True
    for n in needles:
        if n in seg:
            out["needles"][n] = "at cited lines"
        else:
            hits = [i + 1 for i, l in enumerate(lines) if n in l]
            out["needles"][n] = f"moved: lines {hits[:5]}" if hits else "absent"
            ok = False
    out["premise"] = "confirmed" if ok else ("moved" if all(not v.startswith("absent") for v in out["needles"].values()) else "wrong")
    return out


def premise(*cites: dict) -> str:
    """Combined premise label over several cited ranges."""
    labs = {c["premise"] for c in cites}
    return "wrong" if "wrong" in labs else ("moved" if "moved" in labs else "confirmed")


def sessions() -> list[Path]:
    return sorted(p for p in SESS.glob("S*") if p.is_dir())
