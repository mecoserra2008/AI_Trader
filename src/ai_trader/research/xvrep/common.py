"""XVREP shared pieces (IDEATION-6 2026-12-29f section 6.4, charter v3).

Candidates: REP-FREAD-TF (primary: H-AUD-FREAD on Bybit TradFi perps), REP-FREAD-XV (H-AUD-FREAD-24H on OKX / Hyperliquid,
only if a settled-funding history is on disk) and MEC-TPWICK (take-profits trigger on LastPrice: do last-only TP-level
crossings revert more often than crossings mark confirms?).

Measurement only. Inputs are read-only: the lake (Lake.read_asof: funding, 1h last / mark bars, instruments), READAUD /
REPL-2b derived files (data/research/readaud, data/research/repl2b), the cross-venue tape (data/journal/xvenue, counts only).
Outputs go to data/research/xvrep/ (guarded). Nothing is downloaded; config/, the lake, desk loops, crates and pinned
functions are never written.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import binom_sf, holm, jsonable, norm_sf, overall, p_ge_boot, p_le_boot, sidak, two_seg  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xvrep"
RA = ROOT / "data" / "research" / "readaud"
R2B = ROOT / "data" / "research" / "repl2b"
XV = ROOT / "data" / "journal" / "xvenue"
H1 = 3_600_000
DAY = 86_400_000
SEED = 20261229
VERSION = "xvrep.v1"


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def utc(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                         # research.knowledge_cutoff


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"XVREP refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("XVREP",)) -> dict:
    """ai_trader.research.diary.entry, with the bytes it appended captured (LF) for staging on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    """ai_trader.research.hypotheses.record with SC-1 defaults; the appended bytes are captured (LF) for staging."""
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "XVREP")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row


def finite(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


_ = np
