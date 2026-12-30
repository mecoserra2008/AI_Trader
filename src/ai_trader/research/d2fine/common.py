"""D2FINE shared pieces (IDEATION-19 2026-12-30h programme 7, charter v4): constants, guarded writes, the RB-1 gate and the
captured appends to the shared files.

Ids: D-D2FINE-P (premise outputs, descriptive), MEC-D2FOMC-5M (primary, mechanical, prior 0.26) and MEC-D2FOMC-5M-L (IP-1
later read on 2027 meetings).

Measurement only. Inputs are read-only: the release calendar data/research/news/events/events.parquet and the lake's Bybit
linear LAST 5m bars of BTCUSDT (Lake.read_asof, one year at a time; the only symbol of the 5m file, 2020-04-01 .. 2026-09-27
17:30 UTC); for RB-1 the lake's Bybit 1h BTCUSDT bars, D2SCOPE's frozen code and bn1h (vovrep.data.bn_bars); for the later read
the lake's flow_1m (Bybit linear BTCUSDT, the exact rollup of the collector's 3 s candles). Derived data go to
data/research/d2fine/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine,
the live gates and pinned / frozen functions (relgap, d2gate, d2scope, vovrep) are imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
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
OUT = ROOT / "data" / "research" / "d2fine"
CAP = OUT / "append"
VERSION = "d2fine.v1"
PROGRAMME = "D2FINE"
SEED = 20261930
MIN = 60_000
DAY = 86_400_000
CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff
AS_OF = datetime(2026, 12, 30, tzinfo=UTC)      # rows known before this instant (the 5m file was written 2026-11-07)

# ET-date grid of the 5m design: the file starts 2020-04-01 00:00 UTC and ends with the bar opening 2026-09-27 17:30 UTC
D0, D1 = "2020-04-01", "2026-09-28"
YEARS = tuple(range(2020, 2027))

# windows in minutes after the 14:00 ET statement: [lo, hi)
WINDOWS = {"A": (60, 90),          # +60 .. +90 (inside the proposed 90-min window)
           "B": (90, 120),         # +90 .. +120 (outside it: the target)
           "PC": (30, 60),         # press-conference half hour (arm)
           "PL": (120, 180),       # +120 .. +180 placebo arm (the press conference is over)
           "H15": (60, 120)}       # the 15:00 ET hour (RB-1: D2SCOPE's 15:00 ET bar from 5m aggregation)
BAR = 5                            # minutes

ERAS = {"E1": (ms(2020, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT)}
IS_ERAS = ("E1", "E2", "E3")
HO = (CUT, ms(2026, 9, 28))
SEGS = ERAS | {"HO": HO}

A_H0 = 1.2                         # A clause: lb90(RR_A) > 1.2  <=>  RR_A above the 95th pct of placebo RR at 1.2 injected
B_H = 1.5                          # B clause: ub90(RR_B) < 1.5  <=>  RR_B below the 5th pct of placebo RR at 1.5 injected
ALPHA = 0.05                       # one-sided (the 90 % two-sided band's tail)
CAP_K = 50.0                       # RELGAP's winsorising: 50 x the trailing median of that window's value
MED_WINDOW, MED_MIN = 56, 20
N_REF = 2000
N_BOOT = 10_000
MIN_REL_IS = 30                    # fewer IS meetings with a pair -> inconclusive
MIN_REL_HO = 2

LATER_LO, LATER_HI = ms(2027, 1, 1), ms(2028, 1, 1)
LATER_READ = "2028-01-10"
LATER_D0, LATER_D1 = "2026-11-07", "2028-01-01"
MIN_REL_LATER = 5

IDS = ("D-D2FINE-P", "MEC-D2FOMC-5M", "MEC-D2FOMC-5M-L")
FAMILY = "DESKAUD"
PRIOR = {"MEC-D2FOMC-5M": 0.26, "MEC-D2FOMC-5M-L": 0.26}


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/d2fine/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/d2fine/)")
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
        raise SystemExit("D2FINE: premise.json missing (run the premise step D-D2FINE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"D2FINE: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def era_of(t_ms: int, segs: dict = SEGS) -> str | None:
    for s, (a, b) in segs.items():
        if a <= t_ms < b:
            return s
    return None


# ============================================================================ captured appends
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def origin_registry(rev: str = "origin/main") -> dict:
    from ai_trader.research.relgap.common import origin_registry as _o

    return _o(rev)


def diary(kind: str, title: str, body: str, hyps=(), tags=("D2FINE",)) -> dict:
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


def finite(x) -> np.ndarray:
    x = np.asarray(x, float)
    return x[np.isfinite(x)]
