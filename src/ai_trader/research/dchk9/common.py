"""DCHK9 shared pieces: paths, origin-file reads for the premise step (PS-1), output helpers, small DuckDB connection."""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "dchk9"
LAKE = ROOT / "data" / "lake"
DESK_ARCH = ROOT / "research" / "desk"
CH_DIR = ROOT / "data" / "desk" / "challenge"
REG = "f0428aa"
BASE_REF = "origin/main"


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


def read_json(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default


def jsonl(p: Path) -> list[dict]:
    out = []
    if not p.is_file():
        return out
    with p.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


# ------------------------------------------------------------------------------------------------ premise step (PS-1)
def origin_text(path: str, ref: str = BASE_REF) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], capture_output=True, check=True)
    return r.stdout.decode("utf-8", errors="replace")


def cited(path: str, a: int, b: int, needles: list[str], ref: str = BASE_REF) -> dict:
    """Does every needle occur in lines a..b (1-based, inclusive) of the file at origin? If not, where is it now?"""
    lines = origin_text(path, ref).split("\n")
    seg = "\n".join(lines[a - 1:b])
    out: dict[str, Any] = {"cite": f"{path}:{a}-{b}" if b != a else f"{path}:{a}", "needles": {}}
    ok = True
    for n in needles:
        if n in seg:
            out["needles"][n] = "at cited lines"
        else:
            hits = [i + 1 for i, line in enumerate(lines) if n in line]
            out["needles"][n] = f"moved: lines {hits[:5]}" if hits else "absent"
            ok = False
    out["premise"] = "confirmed" if ok else ("moved" if all(not v.startswith("absent") for v in out["needles"].values()) else "wrong")
    return out


def premise(*cites: dict) -> str:
    labs = {c["premise"] for c in cites}
    return "wrong" if "wrong" in labs else ("moved" if "moved" in labs else "confirmed")


def duck(mem: str = "300MB"):
    import duckdb

    c = duckdb.connect(":memory:")
    c.execute(f"SET memory_limit = '{mem}'")
    c.execute("SET threads = 1")
    c.execute("SET TimeZone = 'UTC'")
    return c


def q(p: Path) -> str:
    return str(p).replace("\\", "/")
