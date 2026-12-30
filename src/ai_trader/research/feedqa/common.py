"""FEEDQA shared pieces (IDEATION-17 2026-12-30f programme 7, charter v4): constants, guarded IO, the RB-1 gate and the
captured appends to the shared files.

Ids: D-FEEDQA-P (premise), AUD-DVOL-LABEL (primary, audit), MEC-FNG-PRICE (mechanical), and the exact checks D-OPTHIST-QA,
D-ALTSERIES-PIT, D-COTX-QA, D-COT-ASOF, D-LATER-FEEDS (descriptive).

Measurement and audit only. Inputs are read-only:
  * the lake's alt_series through storage.Lake.read_asof at the frozen DATA_ASOF (DVOL, the SVI surface, Fear & Greed),
    extracted once by the premise to data/research/feedqa/inputs/ and pinned by sha256;
  * data/research/cotx/raw/*.parquet (BTC-USD for MEC-FNG-PRICE; the 57 markets for D-COTX-QA);
  * data/raw/cftc/*.parquet and data/cftc/*.parquet (D-COT-ASOF);
  * research/desk/<date>/<slot>/tape.json and news.json (the printed players / Fear & Greed values, reproduced);
  * research/ledger/forward_reads.yaml and research/hypotheses.yaml at origin (D-LATER-FEEDS);
  * the option history data/research/options, options_eth, deribit_ticks, tardis_deribit (D-OPTHIST-QA only): opened
    READ-ONLY ('rb' / pyarrow readers), never written, moved, renamed or touched; stat (size, mtime_ns) before = after
    is part of the check.
Derived data go to data/research/feedqa/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the
lake, storage code, desk loops, the engine and pinned / frozen functions are imported at most, never edited.
Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "feedqa"
INP = OUT / "inputs"
CAP = OUT / "append"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
VERSION = "feedqa.v1"
PROGRAMME = "FEEDQA"
SEED = 20261737
N_BOOT = 10_000
DAY_MS = 86_400_000
OPT_DIRS = ("options", "options_eth", "deribit_ticks", "tardis_deribit")   # under data/research; read-only
OPT_MANIFEST = ROOT / "data" / "research" / "ideation13" / "opt_manifest.jsonl"
OPT_MANIFEST_SHA = "ceeae4011563fd69dfea386f7e6ba6251401a1490f4ef008522abeb4abab524a"

# ------------------------------------------------------------------------------------------------- registered constants
DATA_ASOF = datetime(2026, 12, 30, 13, 0, tzinfo=UTC)   # every lake read of the tests is read_asof(DATA_ASOF)
CUT = date(2026, 7, 1)                                  # research.knowledge_cutoff: llm_in_sample < CUT <= clean_holdout

# AUD-DVOL-LABEL
COINS = ("BTC", "ETH")
DVOL_SYM = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
HI, LO = 0.90, 0.10                                     # live/players.PATTERN_RULES dvol_high_pct / dvol_low_pct
WINDOW_DAYS = 90
ASOF_HOUR, ASOF_MIN = 8, 5                              # day d is read at d 08:05 UTC: SVI 08:00 (known 08:01), DVOL 07:00 bar
DVOL_ERAS = {"E1": (date(2021, 6, 22), date(2023, 1, 1)),   # first full 90-day DVOL window (DVOL starts 2021-03-24)
             "E2": (date(2023, 1, 1), date(2025, 1, 1)),
             "E3": (date(2025, 1, 1), CUT),
             "HO": (CUT, date(2026, 12, 31))}
AGREE_H0, AGREE_H1 = 0.80, 0.85
DVOL_BLOCK = 20

# MEC-FNG-PRICE
FNG_ERAS = {"E1": (date(2018, 2, 1), date(2021, 1, 1)),
            "E2": (date(2021, 1, 1), date(2024, 1, 1)),
            "E3": (date(2024, 1, 1), CUT),
            "HO": (CUT, date(2026, 12, 31))}
R2_H0, R2_H1 = 0.50, 0.60
FNG_BLOCK = 30
FNG_BOOT = 4_000
FNG_FEATURES = ("r30", "lnrv30", "r7", "dd90")

FAMILY_LABEL = "DESKAUD"                                # ledger family FORECAST (checked with ledger.family_of)
LEDGER_FAMILY = "FORECAST"
PRIOR = {"AUD-DVOL-LABEL": 0.300, "MEC-FNG-PRICE": 0.260}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
D_IDS = ("D-FEEDQA-P", "D-OPTHIST-QA", "D-ALTSERIES-PIT", "D-COTX-QA", "D-COT-ASOF", "D-LATER-FEEDS")


def era_of(d: date, eras: dict) -> str | None:
    for k, (a, b) in eras.items():
        if a <= d < b:
            return k
    return None


# ============================================================================ IO, hashes, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/feedqa" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/feedqa/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def is_opt_path(p: Path) -> bool:
    s = str(Path(p).resolve()).replace("\\", "/")
    return any(f"/data/research/{d}/" in s + "/" for d in OPT_DIRS)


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
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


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


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed and the pinned inputs unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FEEDQA: premise.json missing (run the premise step D-FEEDQA-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FEEDQA: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"FEEDQA: input {rel} changed since the premise (RB-1)")
    return pr


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FEEDQA",)) -> dict:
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


# ----------------------------------------------------------------------- origin ledger N (never the stale working tree)
def ledger_root() -> Path:
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
