"""CAPTRUE shared pieces (IDEATION-19 2026-12-30h, commit 08671d6, programme 3 CAPTRUE; charter v4): constants, guarded
writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-CAPTRUE-P (premise, descriptive), MEC-STOPTRUTH-BYNEW (primary, mechanical), OSA-STOPCAP-SHADOW (own structural vs
alternative) and, where the premise's holdout power is below 0.5, IP-1 later reads.

Measurement only. Inputs are read-only:
  * data/research/casclong/by1h (Bybit 1h perps, file start 2024-12-01) through stresscorr.data.read_by1h / valid_bars, the
    universe from sighar.data.by_new_coins (by1h crypto minus pegged, minus every coin with a casclong/bn1h file);
  * data/research/casclong/bn1h (+ refresh) through STOPBN's frozen stream (stopbn.data.bn_stream) for RB-1 and the shadow
    contest on Binance; the lake's Bybit 1h / 4h bars for universe L through killmon.stopcap.load_stream_per_symbol (as of
    2026-12-29) for the shadow contest on Bybit.
Pinned / frozen code is imported, never edited: risk.stop_posterior (H-STOP1), agent.trend_sleeves, gateaud.cap,
killmon.stopcap, stopbn (frozen at e92fcc1), sighar.data (frozen at 02d4a09), stresscorr.data, cryeq.cap. Derived data go to
data/research/captrue/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write; config/, crates/, desk loops,
the engine, gates and the live stop cap are read at most. Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "captrue"
CAP_DIR = OUT / "append"
VERSION = "captrue.v1"
PROGRAMME = "CAPTRUE"
SEED = 20261930
DAY = 86_400_000
WEEK = 7 * DAY
H1 = 3_600_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t: int | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = datetime(2026, 12, 29, tzinfo=UTC)      # every frame is built as of this instant (GATEAUD / STOPBN's)
CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff
BY_FILE_START = ms(2024, 12, 1)                 # first bar of every early by1h file: no listing burn-in for these (SIGHAR's rule)
BY_END = ms(2026, 12, 29)                       # by1h bars opening before this instant (the files end 2026-12-19 .. 12-28)
BY_SEGS = {"IS": (ms(2024, 7, 1), CUT), "HO": (CUT, BY_END)}     # by entry; one regime (by1h has no coin before 2024-12)
PRIOR_CAP = 4.0                                 # H-STOP1 prior (stop_posterior.PRIOR_CAP_SIGMA)
FLOOR_CODED = 0.05                              # H-STOP1 MAE floor (stop_posterior.MAE_FLOOR_SIGMA), the as-coded cap
TRUTH_K = 6.0                                   # GATEAUD's truth estimand (the hard upper placement bound)
ARM_TRUTH_K = 5.0
BAND = (3.8, 4.8)                               # MEC-STOPTRUTH-BYNEW: the truth's 90 % interval inside this band
AGE_YOUNG_D = 365                               # arm: coins listed < 365 days at entry
N_BOOT = 2000
# OSA-STOPCAP-SHADOW: weekly shadow-truth cap
SH_WINDOW = 52 * WEEK                           # trailing 52 weeks of RESOLVED shadow winners (by shadow exit time)
SH_N0 = 50                                      # shrinkage to the 4.0 prior: cap = (n q90 + n0 4.0) / (n + n0)
SH_BOUNDS = (3.5, 5.0)
SH_N0_ARMS = (25, 100)
SH_BLOCK = 13                                   # stationary bootstrap of weekly marks, mean block 13 weeks
# Binance eras (STOPBN's) and Bybit universe-L segments (GATEAUD's CAP_IS / CAP_HO)
BN_ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT), "HO": (CUT, ms(2026, 12, 28))}
BYL_SEGS = {"IS": (ms(2022, 1, 1), CUT), "HO": (CUT, ms(2026, 12, 29))}
# segment -> (stream, replay start, replay end, first mark / target entry start). IS eras restart flat (STOPBN / GATEAUD);
# HO continues the last IS replay through the holdout (the rule as it would stand at the cutoff), marks and target from CUT.
SH_SEGS = {"bn:E1": ("bn", BN_ERAS["E1"][0], BN_ERAS["E1"][1], BN_ERAS["E1"][0]), "bn:E2": ("bn", BN_ERAS["E2"][0], BN_ERAS["E2"][1], BN_ERAS["E2"][0]),
           "bn:E3": ("bn", BN_ERAS["E3"][0], BN_ERAS["E3"][1], BN_ERAS["E3"][0]), "bn:HO": ("bn", BN_ERAS["E3"][0], BN_ERAS["HO"][1], CUT),
           "byL:IS": ("byL", BYL_SEGS["IS"][0], BYL_SEGS["IS"][1], BYL_SEGS["IS"][0]), "byL:HO": ("byL", BYL_SEGS["IS"][0], BYL_SEGS["HO"][1], CUT)}
SH_IS = ("bn:E1", "bn:E2", "bn:E3", "byL:IS")
SH_HO = ("bn:HO", "byL:HO")
# RB-1 targets (STOPBN res.json, commit 1aa6c70): era-end caps and 6-sigma truth q90s on Binance
STOPBN_RES = ROOT / "data" / "research" / "stopbn" / "res.json"

FAMILY = {"D-CAPTRUE-P": "DESKAUD", "MEC-STOPTRUTH-BYNEW": "DESKAUD", "OSA-STOPCAP-SHADOW": "DESKAUD",
          "MEC-STOPTRUTH-BYNEW-L": "DESKAUD", "OSA-STOPCAP-SHADOW-L": "DESKAUD"}
PRIOR = {"MEC-STOPTRUTH-BYNEW": 0.260, "OSA-STOPCAP-SHADOW": 0.200, "MEC-STOPTRUTH-BYNEW-L": 0.260, "OSA-STOPCAP-SHADOW-L": 0.200}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/captrue" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/captrue/)")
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
        raise SystemExit("CAPTRUE: premise.json missing (run the premise step D-CAPTRUE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"CAPTRUE: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CAPTRUE: input {rel} changed since the premise (RB-1)")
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("CAPTRUE",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line (others write concurrently) are captured
    (LF) for the commit on origin's blob."""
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
