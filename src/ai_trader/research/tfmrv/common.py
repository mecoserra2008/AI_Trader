"""TFMRV shared pieces (IDEATION-22 2027-01-02a programme TFMRV, charter v4): constants, guarded writes, the RB-1 gate and
the captured appends to the shared files.

Ids: D-TFM-P (premise, descriptive), OSA-TFM-YOUNG (own structural vs alternative: a small pooled transformer vs the pooled
panel HAR for young Bybit-only coins' next-day variance) and its IP-1 later read OSA-TFM-YOUNG-L.

Measurement only. Inputs are read-only: data/research/casclong/by1h (Bybit linear 1h, 2024-12-01 .. 2026-12-18) through
SIGHAR's frozen builders (sighar.data.by_bars_frame / coin_origins, frozen at 02d4a09), SIGHAR's design
(data/research/sighar/design.parquet: the by1h-new universe and listing ages) and features.realized.daily_measures. Derived
data go to data/research/tfmrv/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake,
src/ai_trader/desk/, tools/, desk loops, the engine and pinned / frozen functions are imported at most, never edited.
Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "tfmrv"
CAP = OUT / "append"
VERSION = "tfmrv.v1"
PROGRAMME = "TFMRV"
DAY = 86_400_000

CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff
FILE_START = datetime(2024, 12, 1, tzinfo=UTC)
END = datetime(2026, 12, 19, tzinfo=UTC)                   # by1h's last bars 2026-12-18
AGE_DAYS = 365                                             # SIGHAR's young split
WIN = 30                                                   # transformer window (days)
POOL_MIN_DAYS = 180                                        # panel HAR pool: coins with >= 180 days of history (OSA-PANELHAR-L)
SHRINK_K = 60.0                                            # intercept shrinkage weight (days)
NW_LAG = 7
SEEDS = (20270101, 20270102, 20270103, 20270104, 20270105)  # 5 fixed seeds (ensemble = mean of variance forecasts)
SEED = 20270222

# transformer (the ideation's size: H-MODX-S3's 2 layers, d 16, 2 heads) and its fixed training recipe (no outcome tuning)
TF = {"d_model": 16, "nhead": 2, "layers": 2, "ff": 32, "dropout": 0.1, "epochs": 4, "batch": 512, "lr": 2e-3, "wd": 1e-4,
      "max_train": 20_000}

IDS = ("D-TFM-P", "OSA-TFM-YOUNG", "OSA-TFM-YOUNG-L")
FAMILY = {k: "DESKAUD" for k in IDS}
PRIOR = {"OSA-TFM-YOUNG": 0.067, "OSA-TFM-YOUNG-L": 0.067}


def ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def month_starts(lo: datetime, hi: datetime) -> list[datetime]:
    out, y, m = [], lo.year, lo.month
    while True:
        t = datetime(y, m, 1, tzinfo=UTC)
        if t >= hi:
            return out
        if t >= lo:
            out.append(t)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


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
    if "/data/research/tfmrv" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tfmrv/)")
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


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def code_pins() -> dict:
    """sha256[:16] of the LF bytes of the frozen TFMRV modules."""
    d = Path(__file__).parent
    return {n: hashlib.sha256((d / f"{n}.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
            for n in ("common", "data", "models", "stats", "run")}


def fn_pins() -> dict:
    from ai_trader.features import realized
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.sighar import data as SD
    from ai_trader.research.sighar import stats as SS

    fns = {"sighar.data.by_bars_frame": SD.by_bars_frame, "sighar.data.coin_origins": SD.coin_origins, "sighar.data.har_print": SD.har_print,
           "sighar.stats.ql": SS.ql, "features.realized.daily_measures": realized.daily_measures, "modelrisk.common.nw_var_mean": MC.nw_var_mean}
    return {k: src_sha(v) for k, v in fns.items()}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed and the inputs / code unchanged."""
    from ai_trader.research.sighar.common import by1h_manifest

    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFMRV: premise.json missing (run D-TFM-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFMRV: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    if by1h_manifest()["combined"] != pr["pins"]["by1h_combined"]:
        raise SystemExit("TFMRV: by1h files changed since the premise (RB-1)")
    if fn_pins() != pr["pins"]["functions"]:
        raise SystemExit("TFMRV: a frozen function changed since the premise (RB-1)")
    if code_pins() != pr["pins"]["code"]:
        raise SystemExit(f"TFMRV: frozen TFMRV code changed since the premise (RB-1): {code_pins()} vs {pr['pins']['code']}")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFMRV",)) -> dict:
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
    """Origin snapshot of the ledger inputs in a scratch folder (env TFMRV_SCRATCH, else the system temp dir), never the repo."""
    import os
    import tempfile

    root = Path(os.environ.get("TFMRV_SCRATCH") or tempfile.gettempdir()) / "tfmrv_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
