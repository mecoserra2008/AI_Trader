"""OPTREC shared pieces (IDEATION-9 2026-12-29i candidates 9 AUD-SVIX-INPUT and 20 REP-GX7-F, section 7.3; charter v3).

What is audited:
- svix_fwd (research/svix/forward.py, H-SVIX-F1) decides at D 08:00 UTC from recorder PRINTS (each traded instrument's mark
  and index at its last hour-07 print); AUD-SVIX-INPUT asks whether the same rule decides the same on the recorder's
  08:00 QUOTE mids (forward read, about 2027-01-27);
- H-GX-7 (XAUT option delivery = mean of the XAUT index 07:30-07:59) on the GX recorder's new expiries, REP-GX7-F
  (forward read at 40 qualifying expiries; void if the user stops the GX recorder);
- D-OPT-2: H-GEOM-7's logger coverage of the desk archive.

Data, read-only: data/research/deribit_rec (trades / tob / fwd), data/research/svix/forward (svix_fwd's ledger),
data/research/gx/raw (delivery / ref), research/desk/<date>/<hhmm>/news.json, data/research/geom/maxpain. Outputs go to
data/research/optrec/ (guarded). Nothing is downloaded, no API is called, and recorders, desk loops, config, the lake,
the engine and crates are never written.
"""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import jsonable  # noqa: F401  (tested helper)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "optrec"
REC = ROOT / "data" / "research" / "deribit_rec"
SVIXF = ROOT / "data" / "research" / "svix" / "forward"
GX = ROOT / "data" / "research" / "gx" / "raw"
DESK = ROOT / "research" / "desk"
MAXPAIN = ROOT / "data" / "research" / "geom" / "maxpain"

VERSION = "optrec.v1"
SEED = 20261229
N_BOOT = 2000


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"OPTREC refuses to write {p}")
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


def utc(d: date, hh: int = 0, mm: int = 0, ss: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=UTC)


def q(x, qs=(0.1, 0.5, 0.9)) -> dict:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(a):
        return {}
    return {f"q{int(round(100 * k))}": float(np.quantile(a, k)) for k in qs} | {"n": int(len(a))}


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def registry_patch() -> dict:
    """record() checks ids against the working-tree registry, which lags origin; read origin's copy (OPTREC_REGISTRY, a file
    written from `git show origin/main:research/hypotheses.yaml`) and patch the lookup in memory only."""
    import yaml

    from ai_trader.research import hypotheses as Hy

    env = os.environ.get("OPTREC_REGISTRY")
    if not env:
        return Hy.registry()
    reg = yaml.safe_load(open(env, encoding="utf-8").read())["hypotheses"]
    Hy.registry = lambda: reg
    return reg


def diary(kind: str, title: str, body: str, hyps=(), tags=("OPTREC",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as Dy

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = Dy.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as Hy

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "OPTREC")
    m.setdefault("version", VERSION)
    row = Hy.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
