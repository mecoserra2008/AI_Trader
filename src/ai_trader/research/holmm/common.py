"""HOLMM shared pieces (IDEATION-21 2027-01-01a programme 4, charter v4; frozen at the premise commit).

Ids: D-HOLMM-P (premise, descriptive), MEC-USHOL-VOLU (primary, mechanical 0.26), the later reads MEC-TFPERP-HOL-L
(mechanical 0.26), MNT-HOLMM-L (monetisation 0.03) and the IP-1 amendment MEC-USHOL-VOLU-L (mechanical 0.26).
MEC-IEV-USHOL-L is HOLOPT's (registered d86ae35) and is not duplicated here.

Design = HOLOPT's (holopt.stats, frozen at f07d8f4) on a new series: per NYSE-holiday weekday H (USHOL's frozen QQQ-gap
list through holopt.common.holidays; 2026-12-22 artefact excluded) x_H = ln v(H) - mean ln v(matched) with USHOL's
registered matched rule 'frozen' (>= 2 matched days holding a value), v = RV24 / QV24 (BTC's UTC-day realised variance per
unit of traded quote value). Segments are HOLOPT's (E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026-07-01 .. 12-17).
Inputs (read-only): casclong/bn1h (main + refresh, screened as vovrep.data.bn_bars), USHOL's frozen rv_daily, QQQ,
events.parquet, the lake (bars 1h and flow_1m / flow_3s partition listing; Lake.read_asof only). Outputs go to
data/research/holmm/ (guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped. Principle 1: no LLM decision
is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "holmm"
CAP = OUT / "append"
VERSION = "holmm.v1"
PROGRAMME = "HOLMM"
SEED = 20270102
CUT = date(2026, 7, 1)                        # research.knowledge_cutoff
IS_SEGS = ("E1", "E2", "E3")                  # bn1h starts 2021-01-01 (HOLOPT's P2020 cell is empty here)
MIN_CELL = 3
N_NULL = 20_000
N_PLACEBO = 4_000
BASKET_MIN = 10                               # coins per day in the alt-basket arm
EFF = (-0.10, -0.20, -0.30)                   # injected effects for IP-1 power

IDS = ("D-HOLMM-P", "MEC-USHOL-VOLU", "MEC-TFPERP-HOL-L", "MNT-HOLMM-L", "MEC-USHOL-VOLU-L")
PRIOR = {"MEC-USHOL-VOLU": 0.26, "MEC-TFPERP-HOL-L": 0.26, "MNT-HOLMM-L": 0.03, "MEC-USHOL-VOLU-L": 0.26}
FAMILY = {"D-HOLMM-P": "TRAIT", "MEC-USHOL-VOLU": "TRAIT", "MEC-TFPERP-HOL-L": "TRAIT", "MNT-HOLMM-L": "WKMM", "MEC-USHOL-VOLU-L": "TRAIT"}
LEDGER_FAMILY = {"TRAIT": "FORECAST", "WKMM": "MM"}     # checked with ledger.family_of on origin's trials.yaml (premise b)
LATER_READ = "2028-01-10"
FIRST_L = date(2027, 1, 18)


def seg_of(d: date) -> str | None:
    from ai_trader.research.holopt import common as HC

    return HC.seg_of(d)


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/holmm/" not in s + "/" or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/holmm/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("HOLMM: premise.json missing (run D-HOLMM-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"HOLMM: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env HOLMM_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("HOLMM_SCRATCH") or tempfile.gettempdir()) / "holmm_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml", "scripts/ops/desk_start.sh"):
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=ROOT, capture_output=True, check=False)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("HOLMM",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as DY

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = DY.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
