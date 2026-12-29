"""D2GATE shared pieces (IDEATION-10 2026-12-29j section 12, AUD-D2-TAIL; charter v3).

Question: the live D2 release gate (src/ai_trader/live/gates.py PRE_MS 5 min, POST_MS 30 min) asks for a >= 2 sigma stop
on new entries from release - 5 min to release + 30 min around CPI / NFP / FOMC. Is the 5m jump rate still >= 1.5x a
matched baseline in (+30, +90] min, i.e. does the window close too early?

Data, read-only: Binance USDT-M 1m klines (data/research/relx/binance_klines_1m, last minute 2026-12-19 23:59 UTC) after
REPL-2's registered filler rule (repl2.common.filler_mask; the lean reader here reproduces repl2.common.read_klines and
the premise checks it), the release calendar data/research/news/events/events.parquet, the BTC D3 state replay
data/research/d3x/btc_state.parquet (an arm) and, for the comparator only, the live journal and gates.json. Outputs go to
data/research/d2gate/ (guarded). Nothing is downloaded; config/, the lake, the live gate, desk loops and crates are not
written; no process is started or stopped.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ai_trader.research.dchk9.common import cited, origin_text  # noqa: F401  (origin reads for PS-1)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "d2gate"
BNK = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
BTC_STATE = ROOT / "data" / "research" / "d3x" / "btc_state.parquet"
VERSION = "d2gate.v1"
SEED = 20261229
N_BOOT = 10_000
MIN = 60_000
B5 = 300_000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------- registered constants
CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
BN_END = ms(2026, 12, 20)                  # first minute NOT on disk (klines end 2026-12-19 23:59 UTC)
SEG = {"IS": (ms(2021, 1, 1), CUT), "HO": (CUT, BN_END)}      # by release time
LATER = (ms(2027, 1, 1), ms(2027, 7, 1))   # AUD-D2-TAIL-L releases (read on or after 2027-07-15)
LATER_READ_FROM = ms(2027, 7, 15)
KINDS = ("cpi", "nfp", "fomc")
TARGET = (30, 90)                          # minutes after the release: 5m bins opening in [t + 30, t + 90) = (+30, +90]
D2_WIN = (-5, 30)                          # the gate's own window (positive control arm): bins opening in [t - 5, t + 30)
LATE = (90, 150)                           # arm: the hour after the target
PROFILE_EDGES = (-30, -5, 0, 5, 15, 30, 45, 60, 75, 90, 120, 150, 180)   # arm: RR per offset bucket (minutes)
BIN_RANGE = (-30, 180)                     # offsets stored per (coin, release, day)
N_BASE = 8                                 # baseline days: the 8 previous same-weekday non-event days
MAX_BACK_WEEKS = 16
MIN_N_REL = 6                              # a (coin, release) pair needs >= 6 of the 12 target bins valid on the release day
MIN_N_BASE = 48                            # ... and >= 48 of the 96 valid on its baseline days
WARMUP_DAYS = 30                           # the earliest baseline day is >= the coin's first kline day + 30 days
RR_H0 = 1.2
RR_H1 = 1.5


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return jsonable(x.item())
        except (ValueError, AttributeError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"D2GATE refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


def jsonl(p: Path) -> list[dict]:
    out = []
    if not Path(p).is_file():
        return out
    with Path(p).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


# ----------------------------------------------------------------------------------------------- the release calendar


def events():
    """CPI / NFP / FOMC rows whose schedule was known by the release (point in time): kind, name, release_ms."""
    import polars as pl

    ev = pl.read_parquet(EVENTS)
    r = ev.filter(pl.col("kind").is_in(list(KINDS)) & (pl.col("schedule_known_ts") <= pl.col("scheduled_ts")))
    return r.select("kind", "name", pl.col("scheduled_ts").dt.epoch("ms").alias("release_ms")).sort("release_ms")


def event_days() -> set[int]:
    """UTC days (ms of 00:00) holding ANY row of the event calendar (every kind): never used as a baseline day."""
    import polars as pl

    ev = pl.read_parquet(EVENTS)
    return {int(t) // DAY * DAY for t in ev["scheduled_ts"].dt.epoch("ms").to_list()}


def baseline_days(t_ms: int, evd: set[int], n: int = N_BASE, max_back: int = MAX_BACK_WEEKS) -> list[int]:
    """Offsets k (weeks back) of the n previous same-weekday days that hold no calendar event, nearest first; fewer if
    max_back weeks do not hold n of them. The baseline window is the release's UTC clock window on day t - k weeks."""
    out = []
    for k in range(1, max_back + 1):
        if (t_ms - k * WEEK) // DAY * DAY in evd:
            continue
        out.append(k)
        if len(out) == n:
            break
    return out


def placebo_time(t_ms: int, evd: set[int]) -> int | None:
    """Power pilot only: the release clock moved to the nearest earlier day (1..3 days back) holding no calendar event."""
    for d in (1, 2, 3):
        p = t_ms - d * DAY
        if p // DAY * DAY not in evd:
            return p
    return None


def segment_of(t_ms: int) -> str | None:
    for s, (a, b) in SEG.items():
        if a <= t_ms < b:
            return s
    return None


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("D2GATE",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    import yaml

    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "D2GATE")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
