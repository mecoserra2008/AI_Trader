"""D2SCOPE shared pieces (IDEATION-18 2026-12-30g programme 3, charter v4): constants, guarded writes, the RB-1 gate and the
captured appends to the shared files.

Ids: D-D2SCOPE-P (premise outputs), REP-D2FOMC-BN1H (primary replication), PH-D2-NFP-2020 (post hoc re-test, cap 0.03),
D-FOMCWIN-COST (exact check: what a FOMC-only 90-min D2 post window would have blocked) and REP-D2FOMC-1H-L (IP-1 later read).

Measurement only. Inputs are read-only: the release calendar data/research/news/events/events.parquet, the Binance 1h perps
data/research/casclong/bn1h (+ bn1h_refresh) through vovrep.data.bn_bars (filler runs of >= 3 h removed), the lake's Deribit
BTC- / ETH-PERPETUAL 1h bars (Lake.read_asof), and for D-FOMCWIN-COST the desk's session files (data/sessions), the live
trade records (data/live/done), the paper book (data/exec/paper_book) and the WS16 replay trades (data/research/ws16/trades).
RB-1 reproductions read data/research/d2gate/bins.parquet and RELGAP's code. Derived data go to data/research/d2scope/
(guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine, the live gates and
pinned / frozen functions (relgap, d2gate, vovrep, stresscorr, xregcry, live.gates) are imported at most, never edited.

Principle 1: no LLM decision is evaluated (D-FOMCWIN-COST counts entries by clock only; it scores no decision).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import (  # noqa: F401  (re-exported helpers, frozen at RELGAP's premise)
    add_days,
    baseline_ks,
    cluster_counts,
    et_date,
    et_ms,
    event_days,
    holm,
    iso,
    jsonable,
    month_of,
    ms,
    norm_sf,
    q,
    releases,
    sidak,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "d2scope"
CAP = OUT / "append"
VERSION = "d2scope.v1"
PROGRAMME = "D2SCOPE"
SEED = 20261830
H1 = 3_600_000
MIN = 60_000
DAY = 86_400_000
CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff
EXCLUDED = frozenset({"SPY", "SPYUSDT"})

# ---------------------------------------------------------------------------------------------------------- REP-D2FOMC-BN1H
ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT)}
IS_ERAS = ("E1", "E2", "E3")
HO = (CUT, ms(2026, 12, 28))                    # bn1h's grid ends with the bar opening 2026-12-27 23:00 UTC
SEGS = ERAS | {"HO": HO}
BN_MIN_BARS = 2000                              # a coin is a unit of an era with >= 2,000 valid bars opening in it (READAUD)
RR_H0, RR_H1 = 1.2, 1.5                         # pass iff RR >= 1.5 and calibrated p < 0.05 at the 1.2 boundary
ERA_DIR = 1.0                                   # era clause: point RR > 1.0 in each IS era; contradicts iff two eras < 1.0
N_BOOT = 10_000
N_REF = 2000
P_ALPHA = 0.05
CAP_K = 50.0                                    # RELGAP's winsorising: 50 x the unit's trailing median of that bar
MED_WINDOW, MED_MIN = 56, 20
MIN_REL_IS = 8                                  # fewer FOMC meetings with a pair in an IS era -> era RR not defined
MIN_REL_HO = 4
ET_BARS = (14, 15, 16)                          # ET hour of the bar open: 14 (0 .. +60, seen), 15 (target), 16 (placebo arm)
TARGET_BAR = 15

# ---------------------------------------------------------------------------------------------------------- PH-D2-NFP-2020
DERIBIT = {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL"}
NFP_LO, NFP_HI = ms(2020, 1, 1), ms(2021, 1, 1)
DB_D0, DB_D1 = "2020-01-01", "2021-01-01"       # ET-date grid of the Deribit 2020 design
DB_AS_OF = datetime(2026, 12, 30, tzinfo=UTC)
DB_WARMUP_DAYS = 0                              # the lake's Deribit history starts 2020-01-01 (not a listing): no warm-up
MIN_REL_NFP = 8

# ---------------------------------------------------------------------------------------------------------- D-FOMCWIN-COST
WIN_PRE, WIN_D2, WIN_90, WIN_120 = 5, 30, 90, 120   # minutes: D2 [t - 5, t + 30]; added (t + 30, t + 90]; (t + 90, t + 120]
DESK_FROM = ms(2026, 11, 7)

# ---------------------------------------------------------------------------------------------------------- later read
LATER_LO, LATER_HI = ms(2027, 1, 1), ms(2028, 1, 1)
LATER_READ = "2028-01-10"

IDS = ("D-D2SCOPE-P", "REP-D2FOMC-BN1H", "PH-D2-NFP-2020", "D-FOMCWIN-COST", "REP-D2FOMC-1H-L")
FAMILY = {"D-D2SCOPE-P": "DESKAUD", "REP-D2FOMC-BN1H": "DESKAUD", "PH-D2-NFP-2020": "DESKAUD", "D-FOMCWIN-COST": "DESKAUD",
          "REP-D2FOMC-1H-L": "DESKAUD"}
PRIOR = {"REP-D2FOMC-BN1H": 0.367, "PH-D2-NFP-2020": 0.030, "REP-D2FOMC-1H-L": 0.367}


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/d2scope/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/d2scope/)")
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
        raise SystemExit("D2SCOPE: premise.json missing (run the premise step D-D2SCOPE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"D2SCOPE: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("D2SCOPE",)) -> dict:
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


def finite_mean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")
