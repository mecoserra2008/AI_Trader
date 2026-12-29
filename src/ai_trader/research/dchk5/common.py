"""DCHK5 shared pieces: paths, the live sector map re-implemented from crates/atx/src/live.rs:976-990, loaders."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "dchk5"
DESK = ROOT / "research" / "desk"
SESS = ROOT / "data" / "sessions"
REG = "59151ad"
SEED = 20261229


def utc(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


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


def load(cid: str) -> dict:
    return json.loads((OUT / f"{cid}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ sector maps
def sectors_yaml(root: Path = ROOT) -> dict:
    return yaml.safe_load((root / "config" / "sectors.yaml").read_text(encoding="utf-8")) or {}


def live_sector_map(doc: dict) -> dict[str, str]:
    """crates/atx/src/live.rs:976-990: one map, `sectors` inserted first, then `overrides` (a later insert wins);
    only string keys and string values are kept."""
    m: dict[str, str] = {}
    for key in ("sectors", "overrides"):
        mp = doc.get(key)
        if isinstance(mp, dict):
            for k, v in mp.items():
                if isinstance(k, str) and isinstance(v, str):
                    m[k] = v
    return m


def clusters_of(symbol: str, sector: str | None, btc_corr: float | None, *, btc_symbol: str = "BTCUSDT", threshold: float = 0.7,
                ignore: tuple[str, ...] = ()) -> list[str]:
    """crates/at-risk/src/live.rs:645-654."""
    out = []
    if sector and sector not in ignore:
        out.append(f"sector:{sector}")
    if symbol == btc_symbol or btc_corr is None or btc_corr > threshold:
        out.append("btc_beta")
    return out


# ------------------------------------------------------------------------------------------------ recorded files
def xs_files() -> list[Path]:
    return sorted(DESK.glob("20*/[0-9][0-9][0-9][0-9]/xs.json"))


def iter_json(paths: list[Path]) -> Iterator[tuple[Path, dict]]:
    for p in paths:
        try:
            yield p, json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue


def session_dirs() -> list[Path]:
    return sorted(p for p in SESS.glob("S2026*") if p.is_dir())


def read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def jsonl(p: Path) -> list[dict]:
    out = []
    try:
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    except OSError:
        pass
    return out
