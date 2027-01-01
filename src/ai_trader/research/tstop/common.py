"""TSTOP shared pieces (IDEATION-20 2026-12-30i, commit d560ecc, programme 3 TSTOP; charter v4): constants, guarded writes,
the RB-1 gate and the captured appends to the shared files.

Ids: D-TSTOP-P (premise, descriptive), MEC-TSTOP-TRUTH (primary, mechanical: bn4h universe L, three eras), MEC-TSTOP-TRUTH-BY
(mechanical: Bybit-only coins, one regime) and, where the premise's holdout power is below 0.5, IP-1 later reads.

Measurement only. Inputs are read-only:
  * data/research/casclong/bn1h (+ bn1h_refresh) through STOPBN's frozen stream (stopbn.data.bn_stream, frozen at e92fcc1);
  * data/research/casclong/by1h through CAPTRUE's frozen per-coin stream (captrue.data.coin_stream, frozen at 5da0f34) on
    sighar.data.by_new_coins' 'new' list (CAPTRUE's premise_b.json).
Pinned / frozen code is imported, never edited: agent.trend_sleeves, gateaud.cap (Stepper), stopbn, captrue, sighar.data,
stresscorr.data, vovrep.data, cryeq.cap. Derived data go to data/research/tstop/ (guarded, < 20 MB). Nothing is downloaded or
deleted; no lake write; config/, crates/, desk loops, the engine, gates and the live time stops are read at most. Principle 1:
no LLM decision is evaluated (72 h is the desk's modal plan parameter, used here as a fixed threshold).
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
OUT = ROOT / "data" / "research" / "tstop"
CAP_DIR = OUT / "append"
VERSION = "tstop.v1"
PROGRAMME = "TSTOP"
SEED = 20270101
DAY = 86_400_000
H1 = 3_600_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t: int | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff
BN_END = ms(2026, 12, 28)                       # bn1h grid end (STOPBN): bars opening before 2026-12-28
BY_END = ms(2026, 12, 29)                       # by1h bars opening before this instant (CAPTRUE)
BN_ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT),
           "HO": (CUT, BN_END)}
IS_ERAS = ("E1", "E2", "E3")
SEGS = ("E1", "E2", "E3", "HO")
BY_SEGS = {"IS": (ms(2024, 7, 1), CUT), "HO": (CUT, BY_END)}   # by entry; one regime (by1h has no coin before 2024-12)
BN_K = 4.0                                      # MEC-TSTOP-TRUTH stream stop: trend_sleeves.STOP_K (STOPBN's stepper whenever the cap > 4.04)
BY_K = 3.96                                     # MEC-TSTOP-TRUTH-BY stream stop: stop_k(pinned 4.0) = 3.96 (CAPTRUE's live walk)
TS_H = 72.0                                     # the desk's modal plan time stop (DCHK20: 72 h on 13 trend intents)
ARM_H = (24.0, 120.0)
T80 = 0.8                                       # arm: time from entry to 80 % of the final MFE
P0 = 0.5                                        # the claim's threshold share
P_ALT = 0.60                                    # power alternative: analyst 0.65 shrunk by a third toward 0.5 (META3), rounded
N_BOOT = 2000
RB1 = {"stopbn_winners": {"E1": 155, "E2": 114, "E3": 171, "HO": 48}, "captrue_6sigma_winners": {"IS": 2660, "HO": 528}}

FAMILY = {"D-TSTOP-P": "DESKAUD", "MEC-TSTOP-TRUTH": "DESKAUD", "MEC-TSTOP-TRUTH-BY": "DESKAUD", "MEC-TSTOP-TRUTH-L": "DESKAUD",
          "MEC-TSTOP-TRUTH-BY-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-TSTOP-TRUTH": 0.260, "MEC-TSTOP-TRUTH-BY": 0.260, "MEC-TSTOP-TRUTH-L": 0.260, "MEC-TSTOP-TRUTH-BY-L": 0.260}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/tstop" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tstop/)")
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
        raise SystemExit("TSTOP: premise.json missing (run the premise step D-TSTOP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"TSTOP: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"TSTOP: input {rel} changed since the premise (RB-1)")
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("TSTOP",)) -> dict:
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
    # another programme may append in the same instant, and a new day's file starts with a header: keep only this entry's block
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


def n_trials(family: str, as_of: str = "2027-01-01") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))
