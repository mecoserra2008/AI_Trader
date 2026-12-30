"""KILLSCALE / RISKDEC constants, write guards, JSON helpers and captured appends to the shared research files (AC-1 commits).

Outputs go to data/research/killscale/ and data/research/riskdec/ only (guarded). Read-only on every input: data/research/{v1ccost,
pktaud, killmon, killfut, deskfix9, liqall, lq2, casclong} outputs, config/*.yaml and the lake. Nothing here changes a kill rule,
PRIOR_NET_R, a risk limit, a leverage setting, a config, the engine, a desk loop or a live file; nothing is downloaded, no
exchange is called, nothing is started or stopped. No balance, equity, wallet, available or margin amount is read or written.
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
OUT = ROOT / "data" / "research" / "killscale"
OUT_RD = ROOT / "data" / "research" / "riskdec"
CAP = OUT / "append"
R = ROOT / "data" / "research"
VERSION = "killscale.v1"
SEED = 20261250
DAY_MS = 86_400_000
H1_MS = 3_600_000
CUT = datetime(2026, 7, 1, tzinfo=UTC)                  # research.knowledge_cutoff: IS < CUT <= HO
ER_FUND = R / "v1ccost" / "er_fund.parquet"
ER_FUND_SHA16 = "05ab664f841576d7"                       # IDEATION-16 provenance (sha256[:16])
SLEEVES = {"A": "trend_zoo_ew", "B": "trend_tsmom30"}

# MEC-HOLDR-XR / OSA-RSD-ROLL eras (entry time, UTC)
ERAS_HOLD = {"2021-22": ("2021-01-01", "2023-01-01"), "2023-24": ("2023-01-01", "2025-01-01"),
             "2025-26H1": ("2025-01-01", "2026-07-01"), "HO": ("2026-07-01", "2027-01-01")}
ERAS_RSD = {"2022-23": ("2022-01-01", "2024-01-01"), "2024-26H1": ("2024-01-01", "2026-07-01"), "HO": ("2026-07-01", "2027-01-01")}
BAND = (math.log(0.8), math.log(1.25))


def ms(dt) -> int:
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt).replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _guard_in(p: Path, base: Path) -> Path:
    p = Path(p).resolve()
    b = base.resolve()
    if b not in p.parents and p != b:
        raise PermissionError(f"refusing to write {p} (outputs go to {b})")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    for b in (OUT, OUT_RD):
        if b.resolve() in p.parents:
            return _guard_in(p, b)
    raise PermissionError(f"KILLSCALE / RISKDEC refuse to write {p} (outputs go to {OUT} or {OUT_RD})")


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


def save(name: str, obj, base: Path = OUT) -> Path:
    p = guard(base / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str, base: Path = OUT):
    return json.loads((base / name).read_text(encoding="utf-8"))


def load_json(p) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)


def er_fund():
    import polars as pl

    sha = sha_file(ER_FUND)
    if not sha.startswith(ER_FUND_SHA16):
        raise RuntimeError(f"er_fund changed: {sha[:16]}")
    return pl.read_parquet(ER_FUND)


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


def diary(kind: str, title: str, body: str, hyps=(), tags=("KILLSCALE",)) -> dict:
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


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, programme: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m: dict[str, Any] = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", programme)
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row


# ----------------------------------------------------------------------- small statistics
def cluster_ids(x) -> np.ndarray:
    _, inv = np.unique(np.asarray(x), return_inverse=True)
    return inv


def q(a, ps=(0.05, 0.10, 0.50, 0.90, 0.95)) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{round(p * 100):02d}": float(np.quantile(a, p)) for p in ps} if len(a) else {}
