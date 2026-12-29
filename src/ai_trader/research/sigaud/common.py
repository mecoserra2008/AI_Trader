"""SIGAUD shared pieces: paths, the write guard (data/research/sigaud/ only), JSON helpers, origin reads (PS-1), segment
constants, captured appends to the shared files (results, diary) for AC-1 commits.

Read-only on everything operational: data/lake, data/journal, research/desk archives, data/research inputs (the BY1H
panel). Nothing is downloaded, deleted, started or stopped. SPYUSDT is excluded from every universe here."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ai_trader.research.dchk9.common import cited, origin_text  # noqa: F401  (origin reads for PS-1)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sigaud"
LAKE = ROOT / "data" / "lake"
BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
XS3_JOURNAL = ROOT / "data" / "journal" / "live_xs_v3"
DESK = ROOT / "research" / "desk"
VERSION = "sigaud.v1"
SEED = 20261229
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPYUSDT"})
TRADFI_TYPES = ("stock", "ETF", "commodity", "forex")


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------- segments (registered)
CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
BY1H_END = ms(2026, 12, 18, 21)            # the panel's last bar opens 2026-12-18 20:00 UTC (closes 21:00)
# TRT-SIGBIAS / AUD-SIG-YOUNG: daily 00:00 UTC origins t with the 24 h window [t, t + 24 h) inside the segment
IS_SEG = (ms(2025, 1, 1), CUT)             # llm_in_sample (the panel starts 2024-12-01; the 30-day burn-in empties December)
HO_SEG = (CUT, ms(2026, 12, 18))           # clean_holdout (last origin 2026-12-17; its window ends 12-18 00:00)
HALVES = {"IS": ((ms(2025, 1, 1), ms(2025, 10, 1)), (ms(2025, 10, 1), CUT)),
          "HO": ((CUT, ms(2026, 9, 24)), (ms(2026, 9, 24), ms(2026, 12, 18)))}
# AUD-XSV3-Q90 (clean holdout only; parts by the line's forecast hour)
XS_A = (ms(2026, 11, 15), ms(2026, 12, 7))
XS_B = (ms(2026, 12, 7), ms(2026, 12, 29, 20))
XS_END = ms(2026, 12, 29, 20)              # every scored window ends at or before this 1h close
XS_READ_AS_OF = ms(2026, 12, 29, 21)       # lake rows known by then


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
        raise SystemExit(f"SIGAUD refuses to write {p}")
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
    print(*a, flush=True)


def read_json(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return default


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
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("SIGAUD",)) -> dict:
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
    m.setdefault("programme", "SIGAUD")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
