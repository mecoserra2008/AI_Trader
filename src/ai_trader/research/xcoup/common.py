"""XCOUP + CRYSTATE shared pieces (IDEATION-19 2026-12-30h programmes 1 XCOUP and 5 CRYSTATE, charter v4): constants, guarded
writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-XCOUP-P (premise, both programmes), MEC-RATESHOCK-CRY (XCOUP primary), MEC-DXYSHOCK-CRY, MEC-GOLDSTRESS-CRY (XCOUP),
MEC-CRYEQ-UPSTATE (CRYSTATE primary); later reads only where the premise's holdout power is < 0.5.

Measurement only. Inputs are read-only: data/research/cotx/raw/{ZT_F, ZN_F, TLT, DX-Y.NYB, UUP, GC_F, BTC-USD, QQQ}.parquet,
BOOKXR's ETH daily (cryeq.data.eth_daily, ETH arm) and the lake's Bybit BTCUSDT 1h (the 16:00 ET arm, cryeq.data.btc_1600et,
Lake.read_asof as of cryeq.common.AS_OF). CRYEQ's and CRYUP's frozen loaders and statistics are imported, never edited.
Derived data go to data/research/xcoup/ and data/research/crystate/ (guarded, < 20 MB each). Nothing is downloaded or deleted.
config/, crates/, the lake, desk loops, the engine and pinned / frozen functions are read at most. SPY / SPYUSDT is excluded.
Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from ai_trader.research.cryeq import common as CQ

era_of = CQ.era_of
episodes = CQ.episodes
holm = CQ.holm
sidak = CQ.sidak
jsonable = CQ.jsonable
sha_file = CQ.sha_file
src_sha = CQ.src_sha
log = CQ.log

ROOT = CQ.ROOT
OUT = ROOT / "data" / "research" / "xcoup"
OUT_S = ROOT / "data" / "research" / "crystate"
CAP = OUT / "append"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
VERSION = "xcoup.v1"
SEED = 20261910
EXCLUDED = CQ.EXCLUDED
AS_OF = CQ.AS_OF

ERAS = CQ.ERAS                       # E1 2018-20, E2 2021-22, E3 2023-25H1 (llm_in_sample)
SEGS = ("E1", "E2", "E3", "GAP", "HO")
IS_ERAS = ("E1", "E2", "E3")
K_SHOCK = 1.5                        # futures shock: |z_F| >= 1.5 (side per id)
K_TAIL = 1.0                         # crypto tail: |z_B| >= 1
W_F = 60                             # futures trailing sd: the previous 60 rows (all finite), ddof 1 (the ideation pilot's)
EPISODE_GAP = CQ.EPISODE_GAP         # 3 calendar days
N_BOOT = 10_000
SHIFT_MIN = 30
MIN_PSEUDO = 5

# XCOUP ids: shock instrument, shock side (-1: z_F <= -1.5, +1: z_F >= +1.5, 0: |z_F| >= 1.5 signed) and outcome direction c
# (score = 1(z_B s c >= 1) - 1(z_B s c <= -1); c = -1: crypto falls on the shock day; c = +1: crypto moves with the shock's sign)
SPEC = {"MEC-RATESHOCK-CRY": {"sym": "ZT_F", "side": -1, "c": -1},
        "MEC-DXYSHOCK-CRY": {"sym": "DX-Y.NYB", "side": +1, "c": -1},
        "MEC-GOLDSTRESS-CRY": {"sym": "GC_F", "side": 0, "c": +1}}
XIDS = tuple(SPEC)
PRIMARY_X = "MEC-RATESHOCK-CRY"

# CRYSTATE
STATE_W = 60                         # trailing correlation of r_b and r_q over the previous 60 paired rows (all required)
STATE_CUT = 0.2
STATE_ERAS = ("E1", "E3")            # the verdict eras (both states present); E2, GAP, HO reported

FAMILY = {"D-XCOUP-P": "DESKAUD", "MEC-RATESHOCK-CRY": "DESKAUD", "MEC-DXYSHOCK-CRY": "DESKAUD", "MEC-GOLDSTRESS-CRY": "DESKAUD",
          "MEC-CRYEQ-UPSTATE": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-RATESHOCK-CRY": 0.260, "MEC-DXYSHOCK-CRY": 0.260, "MEC-GOLDSTRESS-CRY": 0.200, "MEC-CRYEQ-UPSTATE": 0.260}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/xcoup" not in s and "/data/research/crystate" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/xcoup/ or data/research/crystate/)")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj, out: Path = OUT) -> Path:
    p = guard(out / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str, out: Path = OUT):
    return json.loads((out / name).read_text(encoding="utf-8"))


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("XCOUP: premise.json missing (run the premise step D-XCOUP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"XCOUP: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"XCOUP: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("XCOUP",)) -> dict:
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
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, programme: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", programme)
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
