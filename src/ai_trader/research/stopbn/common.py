"""STOPBN shared pieces (IDEATION-18 2026-12-30g, commit 79b23ce, programme 6 STOPBN; charter v4): constants, guarded
writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-STOPBN-P (premise, descriptive), MEC-STOPCAP-BN (primary, mechanical) and, if the premise's holdout power is below
0.5, its IP-1 later read MEC-STOPCAP-BN-L.

Measurement only. Inputs are read-only:
  * data/research/casclong/bn1h (+ bn1h_refresh) through VOVREP's frozen reader vovrep.data.bn_bars (refresh bars after the
    main file's last bar; filler runs of >= 3 h removed), aggregated to complete 4h bars by CRYEQ's read-only stand-in
    cryeq.cap._Stand and fed to research.frame.market_frame (stop sigma forced to robust_bc, the spec in force at AS_OF);
  * the lake's Bybit 1h / 4h bars for the RB-1 reproduction (killmon.stopcap.load_stream_per_symbol, as of 2026-12-29);
  * data/research/gateaud/cap_trades_IS.parquet (GATEAUD's Bybit IS trades, already reported) for the PS-1(d) MAE shape.
Pinned / frozen code is imported, never edited: risk.stop_posterior (H-STOP1), agent.trend_sleeves, gateaud.cap,
killmon.stopcap, vovrep.data, stresscorr.data, cryeq.cap. Derived data go to data/research/stopbn/ (guarded, < 20 MB).
Nothing is downloaded or deleted; no lake write; config/, crates/, desk loops, the engine, gates and the live stop cap are
read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.cryeq import common as CQ

holm = CQ.holm
sidak = CQ.sidak
jsonable = CQ.jsonable
sha_file = CQ.sha_file
src_sha = CQ.src_sha
log = CQ.log

ROOT = CQ.ROOT
OUT = ROOT / "data" / "research" / "stopbn"
CAP_DIR = OUT / "append"
VERSION = "stopbn.v1"
PROGRAMME = "STOPBN"
SEED = 20261860
DAY = 86_400_000
H1 = 3_600_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t: int | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = datetime(2026, 12, 29, tzinfo=UTC)      # every frame is built as of this instant (GATEAUD / D-STOPCAP-ORDER's)
CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff
BN_END = ms(2026, 12, 28)                       # bn1h grid end (vovrep.common.BN_END): bars opening before 2026-12-28
ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT),
        "HO": (CUT, BN_END)}
IS_ERAS = ("E1", "E2", "E3")
SEGS = ("E1", "E2", "E3", "HO")
PRIOR_CAP = 4.0                                 # H-STOP1 prior (stop_posterior.PRIOR_CAP_SIGMA)
FLOOR = 0.05                                    # H-STOP1 MAE floor (stop_posterior.MAE_FLOOR_SIGMA)
ARM_FLOORS = (0.25, 0.5)
N_BOOT = 2000                                   # entry-day bootstrap draws
T_EFFECT = 4.0 + (4.94 - 4.0) * 2.0 / 3.0       # pre-stated effect: GATEAUD's IS cap shrunk by a third toward the prior (META3)
GATEAUD = {"IS": 4.9411991389389005, "HO": 5.209386428219681}   # killmon.stopcap.GATEAUD_IS_CAP / _HO_CAP
LATER = ("2027-01-04", "2027-06-28")            # MEC-STOPCAP-BN-L window (if registered): entries 2027-01-04 .. Monday 2027-06-28
LATER_READ = "2027-07-13"

FAMILY = {"D-STOPBN-P": "DESKAUD", "MEC-STOPCAP-BN": "DESKAUD", "MEC-STOPCAP-BN-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-STOPCAP-BN": 0.260, "MEC-STOPCAP-BN-L": 0.260}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/stopbn" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/stopbn/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def gate() -> dict:
    """RB-1: refuse to run the test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("STOPBN: premise.json missing (run the premise step D-STOPBN-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"STOPBN: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"STOPBN: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP_DIR / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("STOPBN",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up a new file header; stop and rebuild by hand")
    # another programme may append in the same instant: keep only this entry's block and index line
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode("utf-8")
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    while blk.endswith(b"\r\n\r\n\r\n\r\n") or blk.endswith(b"\n\n\n\n"):
        blk = blk[:-2] if blk.endswith(b"\r\n") else blk[:-1]
    lines = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines[0])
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


def ledger_root() -> Path:
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))
