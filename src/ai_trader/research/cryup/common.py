"""CRYUP shared pieces (IDEATION-18 2026-12-30g programme 5 CRYUP and the check bundle DCHK18, charter v4): constants,
guarded writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-CRYUP-P (premise), MEC-CRYEQ-UP (primary), MEC-CRYEQ-UP-L (IP-1 later read, if the premise's holdout power < 0.5),
and the DCHK18 exact checks D-KNOWNTS-IMPACT, D-RL8-REREAD, D-KILL5-NOW, D-SECT-AI (descriptive).

Measurement only. Inputs are read-only:
  * data/research/cotx/raw/{BTC-USD,QQQ,IVV,IWM}.parquet through CRYEQ's frozen loader (cryeq.data, frozen at 6155e74);
  * the lake's Binance ETHUSDT 1h (ETH arm, CRYEQ's post hoc redo cryeq.record.eth_lake_pairs, f1d0736) and Bybit BTCUSDT 1h
    (the 16:00 ET alignment arm, cryeq.data.btc_1600et), read with Lake.read_asof as of cryeq.common.AS_OF.
Derived data go to data/research/cryup/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk
loops, the engine and pinned / frozen functions (cryeq, tflong, rulelive, killscale, killfut, feedqa, redata) are imported at
most, never edited. SPY / SPYUSDT is excluded everywhere. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from ai_trader.research.cryeq import common as CQ

# re-exported helpers of the parent (pure functions; the parent module is imported, never edited)
era_of = CQ.era_of
episodes = CQ.episodes
holm = CQ.holm
sidak = CQ.sidak
jsonable = CQ.jsonable
sha_file = CQ.sha_file
src_sha = CQ.src_sha
log = CQ.log

ROOT = CQ.ROOT
OUT = ROOT / "data" / "research" / "cryup"
CAP = OUT / "append"
VERSION = "cryup.v1"
PROGRAMME = "CRYUP"
SEED = 20261850
EXCLUDED = CQ.EXCLUDED
CUT = CQ.CUT
AS_OF = CQ.AS_OF

# ---------------------------------------------------------------------------------------------- MEC-CRYEQ-UP
K_UP = 1.5                                      # BTC up-stress day: r_B(d) > +1.5 x trailing sd (arm +2.0)
K_ARM = 2.0
ERAS = CQ.ERAS                                  # E1 2018-20, E2 2021-22, E3 2023-25H1 (llm_in_sample)
GAP = CQ.GAP                                    # 2025H2-26H1 reported
HO = CQ.HO                                      # 2026-07-01 .. 2026-12-21 (clean_holdout)
SEGS = ("E1", "E2", "E3", "GAP", "HO")
IS_ERAS = ("E1", "E2", "E3")
EPISODE_GAP = CQ.EPISODE_GAP                    # 3 calendar days (parent's)
D_EFFECT = 0.15                                 # pre-stated (ideation)
N_BOOT = CQ.N_BOOT                              # 10,000
SHIFT_MIN = CQ.SHIFT_MIN                        # 30
LATER_UP = ("2027-01-01", "2028-01-01")         # MEC-CRYEQ-UP-L (if registered)
LATER_UP_READ = "2028-01-10"

FAMILY = {"D-CRYUP-P": "DESKAUD", "MEC-CRYEQ-UP": "DESKAUD", "MEC-CRYEQ-UP-L": "DESKAUD", "D-KNOWNTS-IMPACT": "DESKAUD",
          "D-RL8-REREAD": "DESKAUD", "D-KILL5-NOW": "DESKAUD", "D-SECT-AI": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-CRYEQ-UP": 0.260, "MEC-CRYEQ-UP-L": 0.260}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/cryup" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/cryup/)")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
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
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CRYUP: premise.json missing (run the premise step D-CRYUP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"CRYUP: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CRYUP: input {rel} changed since the premise (RB-1)")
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("CRYUP",)) -> dict:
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
