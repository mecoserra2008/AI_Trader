"""RISKTRT shared pieces (IDEATION-5 2026-12-29e section 6.4, charter v3). Ids: H-TRT-FPHI, H-TRT-MARKGAP, H-TRT-FGUARD
and D-RISKTRT-0. H-TRT-JMP2 (the programme's primary) ran with REPL-2's Binance-kline pass (8b75b90, contradicts).

Measurement only. Inputs are read-only: lake funding / bars (Lake.read_asof), altwk Bybit funding (data/research/altwk), READAUD
derived files, recorded desk snapshots. Outputs go to data/research/risktrt/ (guarded). Nothing is downloaded; config/, the
lake, the funding guard, desk loops and crates are never written. Helpers are REPL-2b's (repl2b.common), re-bound to this
programme's output directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import (  # noqa: F401  (shared, unit-tested helpers)
    CUT, DAY, H1, MIN, ROOT, SEED, binom_sf, fisher_z_p, holm, iso, jsonable, ms, norm_sf, overall, p_ge_boot, p_le_boot,
    sidak, two_seg, utc,
)

OUT = ROOT / "data" / "research" / "risktrt"
VERSION = "risktrt.v1"
CAP = OUT / "append"


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"RISKTRT refuses to write {p}")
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


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("RISKTRT",)) -> dict:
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
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", "RISKTRT")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row


_ = np
