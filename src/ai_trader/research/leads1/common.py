"""LEADS1 shared definitions (block LEADS1, registered 390f270): paths, the write guard, the std verdict rule, Holm and
Sidak, and the later-read date guard. Never writes to data/lake."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "leads1"
REPORT_DIR = ROOT / "research" / "reports" / "leads1_2026-12-29"
AS_OF = datetime(2026, 12, 29, 6, 0, tzinfo=timezone.utc)      # fixed read stamp for the (a) tests
CUT = pd.Timestamp("2026-07-01", tz="UTC")
ALPHA = 0.05
REGISTERED = "390f270"

READ_DATES = {"H-LEADS1-VI1L": date(2028, 1, 18), "H-LEADS1-RTYL": date(2028, 3, 6),
              "H-LEADS1-SP1L": date(2028, 1, 6), "H-LEADS1-TK1L": date(2027, 7, 19)}


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/leads1 and the LEADS1 report folder (never data/lake)."""
    p = Path(p).resolve()
    ok = (OUT.resolve() in p.parents or p == OUT.resolve() or REPORT_DIR.resolve() in p.parents)
    if not ok or (ROOT / "data" / "lake").resolve() in p.parents:
        raise PermissionError(f"LEADS1 writes only under {OUT} or {REPORT_DIR}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def refuse_before(hid: str, today: date | None = None) -> None:
    """Later reads: refuse before the registered read date."""
    today = today or datetime.now(timezone.utc).date()
    if today < READ_DATES[hid]:
        raise SystemExit(f"{hid} is read on or after {READ_DATES[hid]}; today is {today}")


def seg_verdict(est: float | None, p_right: float | None, p_wrong: float | None, sign: int = 1, alpha: float = ALPHA) -> str:
    """std rule for one segment. `sign` is the registered sign of `est`; p_right is the one-sided p in the registered
    direction, p_wrong in the opposite one."""
    if est is None or p_right is None or not np.isfinite(est):
        return "inconclusive"
    if sign * est > 0 and p_right < alpha:
        return "supports"
    if sign * est < 0 and p_wrong is not None and p_wrong < alpha:
        return "contradicts"
    return "inconclusive"


def combine(is_v: str, ho_v: str) -> str:
    """std rule overall: supports iff both support; contradicts iff both contradict; else inconclusive."""
    if is_v == "supports" and ho_v == "supports":
        return "supports"
    if is_v == "contradicts" and ho_v == "contradicts":
        return "contradicts"
    return "inconclusive"


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - p) ** n) if p is not None and np.isfinite(p) else float("nan")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime, date)):
        return str(x)
    return x


def write_json(name: str, obj: dict) -> Path:
    p = guard(OUT / name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1, default=str)
    return p
