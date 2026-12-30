"""IDEATION-14 exact checks (block IDEATION14-D, registered e2b6aae): paths, the write guard (data/research/ideation14/
only), JSON helpers, the ledger N from origin, and captured appends to the shared research files (results, diary) for
AC-1 commits.

Read-only on everything operational: data/lake (Lake.read_asof only), data/research inputs of other programmes, config/
(read, never written). Nothing is downloaded, deleted, started or stopped; the exchange is never called."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_trader.research.ideation11.common import jsonable, origin_text  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "ideation14"
LAKE = ROOT / "data" / "lake"
R = ROOT / "data" / "research"
VERSION = "ideation14.v1"
PROGRAMME = "IDEATION14"
REGISTERED = "e2b6aae"
SEED = 20261230
AS_OF_DT = datetime(2026, 12, 30, tzinfo=UTC)          # data cut (lake rows with known_ts < AS_OF)
AS_OF = int(AS_OF_DT.timestamp() * 1000)
CAP = OUT / "append"
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"IDEATION14 refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def load_json(p) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


# ----------------------------------------------------------------------- ledger N from origin (never the stale working tree)
def ledger_root() -> Path:
    """A snapshot root holding origin's registry, results and trials.yaml (ledger.n_trials reads them under `root`)."""
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str) -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of="2026-12-30", root=ledger_root())


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("IDEATION14",)) -> dict:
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


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", programme: str = PROGRAMME,
           version: str = VERSION) -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m: dict[str, Any] = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", programme)
    m.setdefault("version", version)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
