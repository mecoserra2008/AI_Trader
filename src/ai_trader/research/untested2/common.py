"""UNTESTED-2 common: constants and guarded writes. Statistics helpers are reused from UNTESTED-1 (untested1.common).

Registered: research/hypotheses_pending/UNTESTED2.yaml. No lake writes: everything derived goes under data/research/untested2/.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.research.untested1.common import _default, holm, nw_t, ols_hac, sidak  # noqa: F401 (re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "untested2"
CUT = datetime(2026, 7, 1, tzinfo=UTC)
SEED = 20261229


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"UNTESTED-2 refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(name: str, obj: Any) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")
    return p


def load_json(name: str) -> Any:
    return json.loads((OUT / name).read_text(encoding="utf-8"))
