"""KILLFUT constants, the write guard, JSON helpers and captured appends to the shared research files (AC-1 commits).

Outputs go to data/research/killfut/ only (guarded). Read-only on every input: data/research/{killmon, deskfix9, ideation14,
ideation13, trendsr, bookx, bookv1, v11u, stresscorr, gateaud, pktaud} outputs and the lake (Lake.read_asof). Nothing here
changes a kill rule, the stop cap, a risk limit, the book, the engine, a desk loop or a live file; nothing is downloaded,
started or stopped.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "killfut"
CAP = OUT / "append"
R = ROOT / "data" / "research"
PROGRAMME = "KILLFUT"
VERSION = "killfut.v1"
SEED = 20261240
DAY_MS = 86_400_000
H1_MS = 3_600_000


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    b = OUT.resolve()
    if b not in p.parents and p != b:
        raise PermissionError(f"KILLFUT refuses to write {p} (outputs go to {b})")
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


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def load_json(p) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)


def q(a, ps=(0.05, 0.10, 0.50, 0.90, 0.95)) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{round(p * 100):02d}": float(np.quantile(a, p)) for p in ps} if len(a) else {}


# ----------------------------------------------------------------------- origin registry / ledger N (never the stale working tree)
def origin_text(rel: str, rev: str = "origin/main") -> str:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def ledger_root() -> Path:
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str) -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of="2026-12-30", root=ledger_root())


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    import yaml

    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("KILLFUT",)) -> dict:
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
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m: dict[str, Any] = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
