"""REDATA shared pieces (IDEATION-17 2026-12-30f programme 5, charter v4): constants, guarded writes, the RB-1 gate, small
statistics helpers and the captured appends to the shared files.

Ids: D-REDATA-P (premise outputs), D-SECT-VINTAGE (premise exact check: which sector-label vintage applies at each date),
D-WICK-PATH (premise exact check: the wick path definition and the intrabar data), REP-SECT-BN (primary), MEC-WICK-XR.

Measurement only. Inputs are read-only: data/research/casclong/bn1h and bn1h_refresh (Binance USD-M 1h perps, through
vovrep.data.bn_bars: refresh bars after the main file's last bar, filler runs of >= 3 hours removed), config/sectors.yaml
(the live effective map: overrides > sectors; read, never written), the lake's Bybit last-price 5m / 1h BTCUSDT bars and
Binance (spot) 1m / 1h ETHUSDT bars (Lake.read_asof at a fixed as_of), and for the RB-1 reproductions only the frozen
deskaud2 (H-AUD-SECT) and repl2b.wick (H-MEC-WICK) code with their own inputs. Derived data go to data/research/redata/
(guarded, < 30 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine and pinned / frozen
functions are imported at most, never edited. Gold / pegged tokens (PAXG, XAUT, USDC, USDE, FDUSD; sector 'gold') are
excluded everywhere.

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
OUT = ROOT / "data" / "research" / "redata"
CAP = OUT / "append"
VERSION = "redata.v1"
PROGRAMME = "REDATA"
SEED = 20261750
H1 = 3_600_000
M5 = 300_000
M1 = 60_000
DAY = 86_400_000
WEEK = 7 * DAY


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


AS_OF = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)   # fixed lake as_of for the premise and the run (known_ts <= as_of)
CUT = ms(2026, 7, 1)                                # research.knowledge_cutoff

# ------------------------------------------------------------------------------------------------------------ REP-SECT-BN
EXCLUDED_SYMBOLS = frozenset({"PAXGUSDT", "XAUTUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT"})
EXCLUDED_SECTORS = frozenset({"other", "gold", "btc"})
NARRATIVE = frozenset({"ai", "rwa", "infra"})       # hindsight-prone (2023+ narratives / DePIN); every other label is protocol-structural
SECT_ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)),       # llm_in_sample eras: Monday origins o with [o, o + 720 h) inside
             "E2": (ms(2023, 1, 1), ms(2024, 7, 1)),
             "E3": (ms(2024, 7, 1), ms(2026, 7, 1)),
             "HO": (ms(2026, 7, 1), ms(2026, 12, 28))}     # clean_holdout (bn1h grid ends with the bar opening 12-27 23:00)
SECT_IS = ("E1", "E2", "E3")
SECT_BAR = 0.03                                    # H1: Delta > 0.03 with lb95 > 0; contradicts iff ub95 < 0.03
SECT_EFFECT = 0.054                                # power is stated at the parent's IS Delta (H-AUD-SECT 0.0536)
MIN_UNIT_BARS = 2000                               # the ideation's unit definition (pilot counts)
N_SIM_SECT = 60                                    # PS-1(d) draws per scenario (premise)

# ------------------------------------------------------------------------------------------------------------ MEC-WICK-XR
WICK_K = 4.0                                       # stop at k house sigma_1h (robust_bc) from the origin's 1h close
WICK_K_ARM = 2.5
WICK_HZ = 24                                       # a stop lives 24 h after its origin (288 5m bars)
WICK_OUT = 3                                       # registered outcome: close of bar j + 3 (15 min after the crossing bar's close)
WICK_OUT_ARMS = (1, 6)                             # 5- and 30-minute arms; 0 = the crossing bar's own close (descriptive)
WICK_ERAS = {"E1": (ms(2020, 4, 1), ms(2023, 1, 1)),
             "E2": (ms(2023, 1, 1), ms(2025, 1, 1)),
             "E3": (ms(2025, 1, 1), ms(2026, 7, 1)),
             "HO": (ms(2026, 7, 1), ms(2026, 9, 28))}      # an origin's 24 h + 30 min window must end inside its era
WICK_IS = ("E1", "E2", "E3")
WICK_BAR = 0.05                                    # H1: excess > 0.05 with day-cluster lb95 > 0.02; contradicts iff ub95 < 0.02
WICK_LB = 0.02
WICK_EFFECT = 0.08                                 # power is stated at an excess of 0.08
NULL_M = 0                                         # registered martingale null: 0 = exact Brownian-bridge extremes per bar
SUBSTEPS = 60                                      # discrete-sub-step null (premise disclosure only): 60 Gaussian sub-steps (5 s)
VOL_HALF = 6                                       # local 5m variance: centred 13-bar mean of the Parkinson variance
N_NULL = 100                                       # martingale draws per run (registered metric)
B_BOOT = 2000

IDS = ("D-REDATA-P", "D-SECT-VINTAGE", "D-WICK-PATH", "REP-SECT-BN", "MEC-WICK-XR")
FAMILY = {"D-REDATA-P": "data_quality", "D-SECT-VINTAGE": "data_quality", "D-WICK-PATH": "data_quality", "REP-SECT-BN": "DESKAUD",
          "MEC-WICK-XR": "DESKAUD"}
PRIOR = {"REP-SECT-BN": 0.260, "MEC-WICK-XR": 0.260}


# ============================================================================ clocks / io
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
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/redata/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/redata/)")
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


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("REDATA: premise.json missing (run the premise step D-REDATA-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"REDATA: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ statistics helpers (unit-tested)
def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def holm(p: dict) -> dict:
    ks = sorted((k for k in p if p[k] is not None), key=lambda k: p[k])
    m, out, run = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * float(p[k])))
        out[k] = run
    return out


def era_verdicts(vs: dict, is_keys) -> str:
    """llm_in_sample verdict over eras: supports iff every IS era supports; contradicts iff any IS era contradicts."""
    v = [vs[k] for k in is_keys]
    if any(x == "contradicts" for x in v):
        return "contradicts"
    if all(x == "supports" for x in v):
        return "supports"
    return "inconclusive"


def cluster_share_boot(y: np.ndarray, g: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Day-cluster bootstrap of the pooled share mean(y): clusters g resampled with replacement; returns B draws."""
    y = np.asarray(y, float)
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    G = int(inv.max()) + 1 if len(inv) else 0
    if G == 0:
        return np.full(B, np.nan)
    n = np.bincount(inv, minlength=G).astype(float)
    s = np.bincount(inv, weights=y, minlength=G)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        den = w @ n
        out[b] = (w @ s) / den if den > 0 else np.nan
    return out


def cluster_share_se(y: np.ndarray, g: np.ndarray) -> float:
    """Analytic cluster-robust SE of the pooled share (CR1 on the linearised cluster sums)."""
    y = np.asarray(y, float)
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    G = int(inv.max()) + 1 if len(inv) else 0
    if G < 2:
        return float("nan")
    p = y.mean()
    e = np.bincount(inv, weights=y - p, minlength=G) / len(y)
    return math.sqrt(G / (G - 1) * float(e @ e))


def wick_rule(excess: float, lb: float, ub: float, bar: float = WICK_BAR, lbar: float = WICK_LB) -> str:
    if not (np.isfinite(excess) and np.isfinite(lb) and np.isfinite(ub)):
        return "inconclusive"
    if excess > bar and lb > lbar:
        return "supports"
    if ub < lbar:
        return "contradicts"
    return "inconclusive"


# ============================================================================ origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("REDATA",)) -> dict:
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
