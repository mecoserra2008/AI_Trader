"""EDGE18 shared pieces (IDEATION-18 2026-12-30g programme 8 EDGE18, charter v4): constants, guarded writes, the RB-1 gate
and the captured appends to the shared files.

Ids: D-WICKFADE-P (premise, descriptive), MNT-WICKFADE-BTC (monetisation edge claim, prior 0.020) and, if the premise's
holdout power is below 0.5, the IP-1 later read MNT-WICKFADE-BTC-L.

Inputs are read-only: the lake's Bybit BTCUSDT last-price 5m bars (Lake.read_asof per calendar year at a fixed as_of) and 1h
bars (MEC-WICK-XR's frozen sigma path: redata.wick.sigma_1h -> deskxr.data.frame_from_bars -> research.frame robust_bc), the
lake's Bybit instruments snapshots (tick size, read only), config/fees.yaml (read only), REDATA's stored outputs
(data/research/redata/res_wick.json, premise_b.json) for the RB-1 reproduction, and MEC-WICK-XR / D-WICK-PATH's frozen code
(redata.wick, redata.common), imported, never edited. Derived data go to data/research/edge18/ (guarded, < 20 MB). Nothing
is downloaded or deleted. No order, no exchange call. config/, crates/, the lake, src/ai_trader/desk/, desk loops, the
engine and pinned / frozen functions are imported at most, never edited. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "edge18"
CAP = OUT / "append"
REDATA = ROOT / "data" / "research" / "redata"
VERSION = "edge18.v1"
PROGRAMME = "EDGE18"
SEED = 20261880
M5 = 300_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


AS_OF = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)   # MEC-WICK-XR's lake as_of (same rows; known_ts <= as_of)
CUT = ms(2026, 7, 1)                                # research.knowledge_cutoff
YEARS = tuple(range(2020, 2027))                    # BTC 5m read one calendar year at a time

# ------------------------------------------------------------------------------------------------ MNT-WICKFADE-BTC
# Eras = MEC-WICK-XR's E1-E3 / HO (redata.common.WICK_ERAS, imported at run time; the ideation's 2020-22 / 2023-24H1 /
# 2024H2-26H1 wording is mapped to the parent's eras: E1 2020-04 .. 2022, E2 2023-24, E3 2025-26H1, HO 2026-07-01 .. 09-28).
IS_ERAS = ("E1", "E2", "E3")
SEGS = ("E1", "E2", "E3", "HO")
K = 4.0                     # MEC-WICK-XR's k (frozen)
K_ARM = 2.5
HZ_BARS = 288               # an order lives 24 h after its origin (the parent's stop life)
EXTRA = 7                   # the parent's completeness margin (every bar from o to o + 24 h + 30 min present)
OUT_BAR = 3                 # registered exit: close of fill bar f + 3 (15 min after the fill bar closes)
OUT_ARMS = (0, 1, 6)        # fill bar's own close (descriptive), +5 min, +30 min
LIMIT_TICKS = 1             # the limit rests 1 tick beyond the stop level (long: below, short: above)
THROUGH_TICKS = 1           # filled only if the 5m low (high) trades through the limit by >= 1 tick
MAKER_BP = 2.0              # config/fees.yaml classes.crypto (VIP0); the file has no dated schedule
TAKER_BP = 5.5
B_BOOT = 2000
N_NULL = 30                 # premise PS-1(d) martingale draws
N_PROXY = 100               # premise IP-1 real-noise proxy: day-sign randomisations
EFFECTS_BP = (2.0, 5.0, 10.0)   # power stated at a true mean net of +2 / +5 / +10 bp per fill
POWER_EFFECT = 5.0              # IP-1 reads the holdout power at +5 bp
LATER = (ms(2026, 10, 1), ms(2027, 7, 1))       # later read window (bars not on disk at registration)
LATER_READ = datetime(2027, 7, 8, tzinfo=UTC)

IDS = ("D-WICKFADE-P", "MNT-WICKFADE-BTC", "MNT-WICKFADE-BTC-L")
FAMILY = {"D-WICKFADE-P": "DESKAUD", "MNT-WICKFADE-BTC": "adverse_selection", "MNT-WICKFADE-BTC-L": "adverse_selection"}
PRIOR = {"MNT-WICKFADE-BTC": 0.020, "MNT-WICKFADE-BTC-L": 0.020}


# ============================================================================ io
def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/edge18" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/edge18/)")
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


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def fn_pins() -> dict:
    from ai_trader.research import frame
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.edge18 import fade as F
    from ai_trader.research.redata import common as RC
    from ai_trader.research.redata import wick as W

    fns = {"redata.wick.sigma_1h": W.sigma_1h, "redata.wick.grid": W.grid, "redata.wick.origins": W.origins, "redata.wick.crossings": W.crossings,
           "redata.wick.era_mask": W.era_mask, "redata.wick.local_var": W.local_var, "redata.wick.sim_bridge": W.sim_bridge,
           "redata.wick.sim_path": W.sim_path, "redata.wick.null_shares": W.null_shares, "redata.common.cluster_share_boot": RC.cluster_share_boot,
           "deskxr.data.frame_from_bars": DXD.frame_from_bars, "research.frame.add_robust_vol": frame.add_robust_vol,
           "research.frame.enrich_bars": frame.enrich_bars, "edge18.fade.bars_5m": F.bars_5m, "edge18.fade.tick_frac": F.tick_frac,
           "edge18.fade.fills": F.fills, "edge18.fade.pnl_bp": F.pnl_bp, "edge18.fade.boot_mean": F.boot_mean, "edge18.fade.rule": F.rule,
           "edge18.fade.era_test": F.era_test, "edge18.fade.design": F.design}
    return {k: src_sha(v) for k, v in fns.items()}


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the frozen functions unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("EDGE18: premise.json missing (run the premise step D-WICKFADE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"EDGE18: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    now = fn_pins()
    for name, h in pr["pins"]["functions"].items():
        if now.get(name) != h:
            raise SystemExit(f"EDGE18: frozen function {name} changed since the premise (RB-1)")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def era_verdicts(vs: dict, is_keys=IS_ERAS) -> str:
    v = [vs[k] for k in is_keys]
    if any(x == "contradicts" for x in v):
        return "contradicts"
    if all(x == "supports" for x in v):
        return "supports"
    return "inconclusive"


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("EDGE18",)) -> dict:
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
    """Origin snapshot of the ledger inputs in a scratch folder (env EDGE18_SCRATCH, else the system temp dir), never the repo."""
    import os
    import tempfile

    root = Path(os.environ.get("EDGE18_SCRATCH") or tempfile.gettempdir()) / "edge18_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
