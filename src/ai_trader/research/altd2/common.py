"""ALTD2 shared pieces (IDEATION-20 2026-12-30i programme 4, charter v4): constants, guarded writes, the RB-1 gate and the
captured appends to the shared files.

Ids: D-ALTD2-P (premise outputs, descriptive), MEC-D2FOMC-ALT1M (primary, mechanical, prior 0.26) and, under IP-1, the later
read MEC-D2FOMC-ALT1M-L (2027 meetings).

Question: does the FOMC +90 .. +120 min variance excess that D2FINE measured on BTC (Bybit 5m, RR_B 2.34) hold on an
equal-weight basket of alts (Binance USDT-M 1m klines)? Measurement only; a strict survival sizes a D2 window's scope, it is
not an edge.

Inputs are read-only: data/research/relx/binance_klines_1m/<SYM>/<YEAR>.parquet (Binance USDT-M 1m klines stored as int
ticks, read one symbol-year at a time, REPL-2's frozen filler rule), the release calendar data/research/news/events/
events.parquet, for RB-1 the lake's Bybit BTCUSDT 5m bars through d2fine's frozen code, and for a venue arm the Bybit public
1m klines data/research/ix/raw/k1m (2026-06-01 .. 2026-12-05 16:59 UTC). Derived data go to data/research/altd2/ (guarded,
< 20 MB); the per-coin window cube is cached outside the repository (ALTD2_CACHE, default the system temp dir). Nothing is
downloaded or deleted. config/, crates/, the lake, desk loops, the engine, the live gates and pinned / frozen functions
(relgap, d2gate, d2fine, repl2) are imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import (  # noqa: F401  (re-exported helpers, frozen at RELGAP's premise)
    et_date,
    et_ms,
    event_days,
    holm,
    iso,
    jsonable,
    ms,
    releases,
    sidak,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "altd2"
CAP = OUT / "append"
BNK = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
IXK = ROOT / "data" / "research" / "ix" / "raw" / "k1m"
CACHE = Path(os.environ.get("ALTD2_CACHE", tempfile.gettempdir())) / "altd2_cache"
VERSION = "altd2.v1"
PROGRAMME = "ALTD2"
SEED = 20270101
MIN = 60_000
DAY = 86_400_000
CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff

# ET-date grid: the Binance 1m files start 2021-01-01; most 2026 files end 2026-12-27 / 28 (14 end 12-27)
D0, D1 = "2021-01-01", "2026-12-27"
YEARS = tuple(range(2021, 2027))
MAJORS = ("BTCUSDT", "ETHUSDT")

# 5m bars k = 0 .. 17 open at +30 + 5k minutes after the 14:00 ET statement; windows are [lo, hi) minutes
BAR = 5
OFF0, OFF1 = 30, 120                            # minutes stored per day (bars)
NBARS = (OFF1 - OFF0) // BAR                    # 18
WINDOWS = {"PC": (30, 60),                      # press-conference half hour (arm)
           "A": (60, 90),                       # +60 .. +90 (arm, calibrated at 1.2)
           "B": (90, 120)}                      # +90 .. +120 (the registered target)
COV = (60, 180)                                 # the ideation pilot's coverage window (1m rows present)
COV_FULL = 118                                  # >= 118 of 120 minutes = 'full window' (pilot)
MEMBER_SHARE = 0.75                             # basket: full window at >= 75 % of the era's meetings (arm: 1.0)
BAR_MIN_FRAC = 0.5                              # a basket bar needs >= half of the basket's members with that bar
WARMUP_DAYS = 30                                # a coin enters the basket 30 days after its first 1m row

ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT)}
IS_ERAS = ("E1", "E2", "E3")
HO = (CUT, ms(2026, 12, 27))
SEGS = ERAS | {"HO": HO}
COLS = ("E1", "E2", "E3", "HO")                 # one basket column per segment (the anchor's segment picks it)

H0 = 1.2                                        # RR_B > 1.2 line (placebo-calibrated)
H_HI = 1.5                                      # companion: RR_B above 1.5
ALPHA = 0.05
CAP_K = 50.0                                    # RELGAP's winsorising: 50 x the trailing median of that window's value
MED_WINDOW, MED_MIN = 56, 20
N_REF = 2000
N_BOOT = 10_000
MIN_REL_IS = 30
MIN_REL_HO = 2

LATER_LO, LATER_HI = ms(2027, 1, 1), ms(2028, 1, 1)
LATER_READ = "2028-01-10"
LATER_D0, LATER_D1 = "2026-07-01", "2028-01-01"
MIN_REL_LATER = 5

IDS = ("D-ALTD2-P", "MEC-D2FOMC-ALT1M", "MEC-D2FOMC-ALT1M-L")
FAMILY = "DESKAUD"                              # D2FINE's registry label (ledger.family_of -> FORECAST)
PRIOR = {"MEC-D2FOMC-ALT1M": 0.26, "MEC-D2FOMC-ALT1M-L": 0.26}


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/altd2/" not in s and "/altd2_cache/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/altd2/ or the cache)")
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


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("ALTD2: premise.json missing (run the premise step D-ALTD2-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"ALTD2: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def era_of(t_ms: int, segs: dict = SEGS) -> str | None:
    for s, (a, b) in segs.items():
        if a <= t_ms < b:
            return s
    return None


def finite(x) -> np.ndarray:
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


# ============================================================================ captured appends
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def origin_registry(rev: str = "origin/main") -> dict:
    from ai_trader.research.relgap.common import origin_registry as _o

    return _o(rev)


def diary(kind: str, title: str, body: str, hyps=(), tags=("ALTD2",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob.
    A new day file's '# Diary' header is captured separately so the commit can drop it when origin already has the file."""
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
    if s_md == 0 and b_md.startswith(b"# Diary"):
        head, _, b_md = b_md.partition(b"## ")
        b_md = b"## " + b_md
        _append(f"{md.name}.header", head)
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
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
