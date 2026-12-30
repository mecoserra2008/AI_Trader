"""LATEREAD3 shared pieces (IDEATION-13 2026-12-30b programme 6, charter v3): the read window, the registered rule, the
write guard (data/research/dbtfund/lateread3/ only; the session's output folder) and JSON helpers.

Read-only on everything operational: data/journal/live_xs_v4 (journal lines), data/research/xs_v4/raw (the shadow loop's
own closed 1h kline cache), data/models/xs_v4/frozen/spec.json (the weights hashes, read only), AUDIT3's stored outputs
(data/research/audit3). scripts/live_xs_v4.py, live/xs_v4.py and the frozen model files are never edited, imported or
run: the xs.v4 writer is hash-pinned by H-XS4's forward read. Nothing is downloaded, deleted, started or stopped.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "dbtfund" / "lateread3"
VERSION = "lateread3.v1"
PROGRAMME = "LATEREAD3"
SEED = 20261245
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


# ---- AUD-XSV4-REL24-L (IDEATION-13 section 6, id 20)
WIN = (ms(2027, 1, 4), ms(2027, 4, 1))     # forecast hours S at 00 UTC in [WIN[0], WIN[1])
XS_END = ms(2027, 4, 1)                    # every 24h window ends at or before this close
READ = ms(2027, 4, 7)                      # read once, on or after
CLAIM = 0.25                               # miss share claimed (> 0.25)
LB_BAR = 0.20                              # nominal miss of a q10-q90 band; the day-cluster lb95 must exceed it
NOMINAL = 0.20
MIN_DAYS = 30                              # scored origins (days) needed for a verdict
PRIOR = 0.03
FAMILY = "DESKAUD"


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/dbtfund/lateread3" not in s:
        raise PermissionError(f"LATEREAD3 refuses to write {p} (outputs go to data/research/dbtfund/lateread3/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def rule(r: dict) -> dict:
    """AUD-XSV4-REL24-L: pass iff the miss share e >= 0.25 and the day-cluster lb95 > 0.20; contradicts iff ub95 < 0.25;
    neither with fewer than MIN_DAYS scored origins (days)."""
    e, lb, ub, days = r.get("e"), r.get("lb95"), r.get("ub95"), r.get("days", 0)
    enough = e is not None and days >= MIN_DAYS
    return {"enough": bool(enough), "pass": bool(enough and e >= CLAIM and lb > LB_BAR), "contra": bool(enough and ub < CLAIM)}


def verdict(rr: dict) -> str:
    return "supports" if rr["pass"] else ("contradicts" if rr["contra"] else "inconclusive")


def power(e_true: float, se: float, z: float = 1.6449) -> float:
    """P(e_hat >= 0.25 and e_hat - z se > 0.20) with e_hat ~ N(e_true, se) (the bootstrap bound approximated by the normal)."""
    from scipy.stats import norm

    cut = max(CLAIM, LB_BAR + z * se)
    return float(norm.sf((cut - e_true) / se))
