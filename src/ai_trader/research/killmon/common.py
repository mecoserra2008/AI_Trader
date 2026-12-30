"""KILLMON constants, the write guard and small helpers.

Outputs go to data/research/killmon/ only (guarded). Read-only on every input: data/research/pktaud/er_trades.parquet,
data/research/{deskfix9, gateaud, bookv1, v11u, v1ch, ideation13} outputs, the lake (Lake.read_asof). Nothing here changes
a kill rule, the stop cap, a risk limit, the engine, a desk loop or a live file; nothing is downloaded, started or stopped.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "killmon"
PROGRAMME = "KILLMON"
VERSION = "killmon.v1"
DAY_MS = 86_400_000
H1_MS = 3_600_000

# ---- AUD-KILLORD-L (IDEATION-14 section 6 id 15)
KILLORD_ID = "AUD-KILLORD-L"
KILLORD_READ = datetime(2027, 6, 1, tzinfo=UTC)          # earliest read; refuses earlier
KILLORD_FINAL = datetime(2028, 1, 10, tzinfo=UTC)        # from here a cohort that is still open is read as data-failed (run false)
KILLORD_SLEEVES = ("trend_zoo_ew", "trend_tsmom30")
KILLORD_N = 100
KILLORD_MARGIN = 0.15                                    # pooled gap >= 0.15 R (point condition)
KILLORD_ALPHA = 0.05
KILLORD_B = 10_000
KILLORD_SEED = 20261230


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).isoformat()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard(p: Path, base: Path | None = None) -> Path:
    p = Path(p).resolve()
    b = Path(base if base is not None else OUT).resolve()
    if b not in p.parents and p != b:
        raise PermissionError(f"KILLMON refuses to write {p} (outputs go to {b})")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def save(name: str, obj, base: Path | None = None) -> Path:
    base = base if base is not None else OUT
    p = guard(base / name, base)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str, base: Path | None = None):
    return json.loads(((base if base is not None else OUT) / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)
