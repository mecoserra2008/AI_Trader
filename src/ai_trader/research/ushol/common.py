"""USHOL common: constants, io guards, origin registry, captured diary / results appends (frozen at the premise commit).

IDEATION-20 2026-12-30i (research/ideation/2026-12-30i_candidates.md, d560ecc) programme 2 USHOL:
  MEC-USHOL-CRY (primary, mechanical): BTC's UTC-day RV24 (sum of 24 squared bn1h log returns) on NYSE-holiday weekdays vs
    matched ordinary days, lr = mean over holidays of [ln RV24(H) - mean ln RV24(matched)], 2021-26H1 in three eras.
  OSA-USHOL-SIGMA (own structural vs alternative): a 0.8 holiday factor on the corrected house daily sigma (variance x 0.64)
    lowers QLIKE vs next-day RV24 by >= 1 % on holiday origins, bn1h coins pooled.
  MEC-USHOL-BTCD (mechanical): BTC-USD daily ln |r| on holidays vs matched days, 2015-17 and 2018-20.
Measurement only: no orders, no downloads, no lake writes, nothing started or stopped; outputs data/research/ushol/.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "ushol"
CAP = OUT / "append"
VERSION = "ushol.v1"
PROGRAMME = "USHOL"
SEED = 20262002
DAY = 86_400_000

QQQ = ROOT / "data" / "research" / "cotx" / "raw" / "QQQ.parquet"
BTCUSD = ROOT / "data" / "research" / "cotx" / "raw" / "BTC-USD.parquet"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
BN_PANEL = ROOT / "data" / "research" / "sighar" / "bn_panel.parquet"     # SIGHAR's rebuilt bn1h origin panel (sigma_1h, rv24)
PINNED = {"QQQ": "1283d21a4a8a2cf8", "EVENTS": "6133404fe9cba040"}        # the ideation's sha256 prefixes

CUT = date(2026, 7, 1)                                   # research.knowledge_cutoff
ERAS = {"E1": (date(2021, 1, 1), date(2023, 1, 1)), "E2": (date(2023, 1, 1), date(2024, 7, 1)),
        "E3": (date(2024, 7, 1), CUT), "HO": (CUT, date(2026, 12, 22))}   # HO ends at QQQ's last row + 1 (2026-12-21)
IS_ERAS = ("E1", "E2", "E3")
PERIODS = {"P1": (date(2015, 1, 1), date(2018, 1, 1)), "P2": (date(2018, 1, 1), date(2021, 1, 1))}   # MEC-USHOL-BTCD

MATCH_WEEKS = (-4, -3, -2, -1, 1, 2, 3, 4)               # FOMCX / O6F
EXCL_DAYS = 3
MIN_MATCHED = 2
MIN_CELL = 3                                              # every clause needs >= 3 holidays per cell (CRYSTATE's lesson)
CLUSTER_DAYS = 3                                          # holidays within 3 calendar days share a bootstrap cluster

FACTOR = 1.33                                             # corrected house daily variance 1.33 x 24 sigma_1h^2
HOL_FACTOR = 0.8                                          # sigma factor (variance x 0.64)
MARGIN = 0.01
Z95 = 1.959963984540054
MIN_PRIOR_ORIGINS = 84                                    # >= 2,000 1h bars before the origin (84 daily origins of the panel)

N_BOOT = 4000
N_NULL = 20000

IDS = ("D-USHOL-P", "MEC-USHOL-CRY", "OSA-USHOL-SIGMA", "MEC-USHOL-BTCD")
PRIMARY = "MEC-USHOL-CRY"
FAMILY = {"D-USHOL-P": "DESKAUD", "MEC-USHOL-CRY": "TRAIT", "OSA-USHOL-SIGMA": "DESKAUD", "MEC-USHOL-BTCD": "TRAIT"}
PRIOR = {"MEC-USHOL-CRY": 0.260, "OSA-USHOL-SIGMA": 0.200, "MEC-USHOL-BTCD": 0.260}


def era_of(d: date) -> str | None:
    for e, (a, b) in ERAS.items():
        if a <= d < b:
            return e
    return None


def period_of(d: date) -> str | None:
    for e, (a, b) in PERIODS.items():
        if a <= d < b:
            return e
    return None


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating | float):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, datetime | date):
        return x.isoformat()
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/ushol" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/ushol/)")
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


def fn_pins() -> dict:
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.signat import data as GD
    from ai_trader.research.ushol import data as D
    from ai_trader.research.ushol import stats as S

    fns = {"deskxr.data.bn_bars_frame": DXD.bn_bars_frame, "deskxr.data.frame_from_bars": DXD.frame_from_bars,
           "signat.data.next24": GD.next24, "ushol.data.hand_holidays": D.hand_holidays, "ushol.data.gap_holidays": D.gap_holidays,
           "ushol.data.calendar": D.calendar, "ushol.data.matched": D.matched, "ushol.data.rv_daily": D.rv_daily,
           "ushol.data.btcusd_abs": D.btcusd_abs, "ushol.data.sigma_panel": D.sigma_panel, "ushol.stats.diffs": S.diffs,
           "ushol.stats.clusters": S.clusters, "ushol.stats.boot": S.boot, "ushol.stats.null_pool": S.null_pool,
           "ushol.stats.null_draws": S.null_draws, "ushol.stats.cry_rule": S.cry_rule, "ushol.stats.ql": S.ql,
           "ushol.stats.sigma_cell": S.sigma_cell, "ushol.stats.sigma_rule": S.sigma_rule,
           "ushol.stats.day_ql": S.day_ql, "ushol.common.rng": rng}
    return {k: src_sha(v) for k, v in fns.items()}


def input_pins() -> dict:
    return {"QQQ": sha_file(QQQ), "BTC-USD": sha_file(BTCUSD), "events": sha_file(EVENTS), "bn_panel": sha_file(BN_PANEL)}


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed, inputs and frozen functions unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("USHOL: premise.json missing (run D-USHOL-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"USHOL: premise checks did not pass: {[k for k, v in pr.get('checks', {}).items() if not v]}")
    if input_pins() != pr["pins"]["inputs"]:
        raise SystemExit("USHOL: an input file changed since the premise (RB-1)")
    now = fn_pins()
    for k, h in pr["pins"]["functions"].items():
        if now.get(k) != h:
            raise SystemExit(f"USHOL: frozen function {k} changed since the premise (RB-1)")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def holm(ps: dict) -> dict:
    items = sorted(((k, v) for k, v in ps.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("USHOL",)) -> dict:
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


def ledger_root() -> Path:
    """Origin snapshot of the ledger inputs in a scratch folder (env USHOL_SCRATCH, else the system temp dir), never the repo."""
    import os
    import tempfile

    root = Path(os.environ.get("USHOL_SCRATCH") or tempfile.gettempdir()) / "ushol_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml", "scripts/ops/desk_start.sh"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return int(L.n_trials_breakdown(family, as_of=as_of, root=ledger_root())["n"])


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())


def _flat(s) -> list[int]:
    if isinstance(s, list | tuple):
        return [v for x in s for v in _flat(x)]
    return [int(s)]


def rng(seed) -> np.random.Generator:
    """numpy Generator from an int or a nested tuple of ints (flattened into one SeedSequence entropy list)."""
    return np.random.default_rng(_flat(seed))
