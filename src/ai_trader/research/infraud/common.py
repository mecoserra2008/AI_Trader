"""INFRAUD shared pieces: paths, the write guard (data/research/infraud/ only), JSON helpers, collector-log parsing,
captured appends to the shared files (results, diary) for AC-1 commits.

Read-only on everything operational: logs/, data/run/governor.jsonl, data/lake (flow_1m, bars, flow_bars,
instruments). Nothing is downloaded, deleted, started or stopped."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.research.dchk9.common import cited, origin_text, premise  # noqa: F401  (origin reads for PS-1)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "infraud"
LOGS = ROOT / "logs"
LAKE = ROOT / "data" / "lake"
GOV_LOG = ROOT / "data" / "run" / "governor.jsonl"
VERSION = "infraud.v1"
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29)          # lake rows with known_ts < AS_OF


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


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"INFRAUD refuses to write {p}")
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


# ------------------------------------------------------------------------------------------ collector / updater logs
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z")
_KV = re.compile(r"(\w+)=(\S+)")
_START = re.compile(r"^### start (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z?")
_STREAM_LBL = re.compile(r"stream=(\S+ \S+)")


def strip(line: str) -> str:
    return _ANSI.sub("", line).rstrip("\r\n")


def line_ts(s: str) -> int | None:
    """Epoch ms of a tracing line ('2026-12-19T09:22:12.568275Z INFO ...'), else None."""
    m = _TS.match(s)
    if not m:
        return None
    t = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
    frac = (m.group(2) or "0")[:3].ljust(3, "0")
    return int(t.timestamp() * 1000) + int(frac)


def kv(s: str) -> dict[str, str]:
    return dict(_KV.findall(s))


def heartbeat_label(s: str) -> str | None:
    m = _STREAM_LBL.search(s)
    return m.group(1) if m else None


def log_files(stem: str) -> list[Path]:
    return sorted(LOGS.glob(f"{stem}_20[0-9][0-9]*.log"))


def iter_log(paths: list[Path]) -> Iterator[tuple[str, int, str]]:
    """Yields (kind, ts_ms, stripped line) per line: kind 'start' ('### start <ts>'), 'exit' ('### exited ...', ts None
    -> the previous line's ts), 'line' (a timestamped tracing line), 'other'. Files in name order (date of the start)."""
    last = None
    for p in paths:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = strip(raw)
                if s.startswith("### start"):
                    m = _START.match(s)
                    if m:
                        last = int(datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC).timestamp() * 1000)
                    yield "start", last, s
                    continue
                if s.startswith("### exited"):
                    yield "exit", last, s
                    continue
                t = line_ts(s)
                if t is not None:
                    last = t
                    yield "line", t, s
                else:
                    yield "other", last, s


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("INFRAUD",)) -> dict:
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
    m.setdefault("programme", "INFRAUD")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
