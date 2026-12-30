"""AUDIT3 shared pieces (IDEATION-12 2026-12-30a programme 5, charter v3): paths, the write guard (data/research/audit3/
only), JSON helpers, origin reads (PS-1 / AC-1), segment constants and the captured appends to the shared files (results,
diary).

Ids: D-AUDIT3-0 (premise outputs), AUD-XSV4-Q90 (primary), MEC-TFSTOPSLIP-SESS (secondary, post hoc re-test).

Read-only on everything operational: data/journal/live_xs_v4, data/research/xs_v4/raw (the shadow loop's own 1h kline
cache), data/models/xs_v4/frozen (hashes only), lake 1h LAST bars, COSTAUD's per-decision files
(data/research/costaud/meas/full/{taker,stop}) and COSTSESS's stored output. Nothing is downloaded, deleted, started or
stopped; config/, crates/, the engine, desk loops, the xs / v4 model and pinned functions are imported at most, never
edited. SPYUSDT is excluded from every universe here.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ai_trader.research.dchk9.common import origin_text  # noqa: F401  (origin reads for PS-1)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "audit3"
CAP = OUT / "append"
XS4_JOURNAL = ROOT / "data" / "journal" / "live_xs_v4"
XS4_RAW = ROOT / "data" / "research" / "xs_v4" / "raw"
XS4_FROZEN = ROOT / "data" / "models" / "xs_v4" / "frozen"
XS4_LATEST = "research/live/xs_v4_LATEST.md"
VERSION = "audit3.v1"
PROGRAMME = "AUDIT3"
SEED = 20261230
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPYUSDT"})


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


def ms_of(s: str) -> int:
    return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp() * 1000)


# ---------------------------------------------------------------------------------------------- segments (registered)
# AUD-XSV4-Q90: clean holdout only (post-cutoff, one regime); parts by the line's forecast hour S
XS_A = (ms(2026, 11, 16), ms(2026, 12, 8))
XS_B = (ms(2026, 12, 8), ms(2026, 12, 30))
XS_END = ms(2026, 12, 30)                  # every scored window ends at or before this 1h close
STALE_MIN = 120.0                          # D-XS3-PIN / DESKFIX-8 stale-line threshold
# MEC-TFSTOPSLIP-SESS: COSTAUD's window [2026-11-07, 12-29), Part A < 12-01 <= Part B (costaud.common.part_of)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return jsonable(x.item())
        except (ValueError, AttributeError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise PermissionError(f"AUDIT3 refuses to write {p} (outputs go to data/research/audit3/)")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def jsonl(p: Path) -> list[dict]:
    out = []
    if not Path(p).is_file():
        return out
    with Path(p).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    return lk


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("AUDIT3",)) -> dict:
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


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    import yaml

    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
