"""SENTAUD shared pieces (IDEATION-9 2026-12-29i section 6 items 5 and 18, section 7.2; programme SENTAUD; charter v3).

What is audited (deterministic card computations; no LLM decision is scored):
- the sentiment card's rising / falling label (desk/sentiment.py trend: last 6 complete hours against a 7-day all-hours
  baseline of ln(1 + mentions per hour)), AUD-SENT-CLOCK and D-SENT-1 / D-SENT-2;
- the lexicon tone (desk/text.py tone) against the SENT LLM tuples' polarity on the same headlines, AUD-TONE-LLM;
- the news card's stale flag, the challenge card's N_net and the option-expiry OI, D-NEWS-1..3; tuple latency, D-SENT-4.

Data, read-only: research/desk/<date>/<hhmm>/{sentiment,news}.json (the desk archive), data/research/sentiment/news
(RSS store) and status.json, logs/desk_collect.log, data/research/sent_llm/tuples, data/desk/challenge/2026*.json,
data/research/deribit_rec/fwd. Outputs go to data/research/sentaud/ (guarded). Nothing is downloaded, no API is called,
config / lake / engine / crates / desk loops are never written.
"""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import holm, jsonable, overall, sidak, two_seg  # noqa: F401  (tested helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sentaud"
DESK = ROOT / "research" / "desk"
STORE = ROOT / "data" / "research" / "sentiment"
NEWS = STORE / "news"
TUPLES = ROOT / "data" / "research" / "sent_llm" / "tuples"
CARDS = ROOT / "data" / "desk" / "challenge"
FWD = ROOT / "data" / "research" / "deribit_rec" / "fwd"
COLLECT_LOG = ROOT / "logs" / "desk_collect.log"

VERSION = "sentaud.v1"
SEED = 20261229
N_BOOT = 2000
H = timedelta(hours=1)

AS_OF = datetime(2026, 12, 29, tzinfo=UTC)            # data cut: snapshots / cards / items known before this
FORWARD_FROM = datetime(2026, 12, 9, tzinfo=UTC)      # data/research/sent_llm/forward_from.json
NEWS3_FROM = datetime(2026, 12, 25, tzinfo=UTC)       # deribit_rec fwd starts 12-25

# ---- AUD-SENT-CLOCK (constants fixed before any outcome; TW-1: nothing tuned)
RECENT_H = 6                                          # sentiment.py:46
FWD_H = 6                                             # forward window [E, E + 6 h)
BASE_DAYS = 7                                         # baseline: the same 6 clock hours on each of the previous 7 days
MIN_BASE_DAYS = 3                                     # covered baseline days needed, else the event is unknown
GRACE = H                                             # an item counts in a window iff seen_ts <= window end + 1 h
DEDUP_H = 6                                           # one event per ticker per 6 h per label group
MARGIN = 0.10                                         # TOST margin on the difference in hit shares
# Premise D-SENTAUD-P re-specified the split and the gate from counts only (no outcome): the ideation's Part A (11-15 ..
# 12-06 from the archive) does not exist, and the replayed grid holds 92 known rising events (17 before 12-07). Part A =
# E before the median known-rising-event day 2026-12-17 (43 events on 20 days), Part B = from 12-17 (49 on 10 days).
CLOCK_SPLIT = datetime(2026, 12, 17, tzinfo=UTC)
CLOCK_END = datetime(2026, 12, 28, 12, tzinfo=UTC)    # last E: E + 6 h + 1 h grace stays well inside the data cut
MIN_EVENTS, MIN_DAYS = 40, 5                          # gate per part (known rising events); was 100 before the premise counts

# ---- AUD-TONE-LLM
TONE_NEUTRAL = 0.05                                   # desk/text.py: |tone| < 0.05 neutral
POL_NEUTRAL = 0.05                                    # LLM polarity: |p| < 0.05 neutral (polarities are multiples of 0.1)
KAPPA_H0, KAPPA_POINT = 0.40, 0.30
MIN_MATCH = 300                                       # under 300 matched headlines: void (ideation)
# Premise: the lexicon is neutral on 156 / 301 matched headlines, the LLM on 11, so the 3-class kappa is capped by the
# marginals at kappa_max 0.356 < 0.4 and the ideation's H1 (kappa < 0.4) would hold mechanically. The registered metric is
# the 2-class sign kappa on headlines where both are non-neutral; the gate applies to that subset.
MIN_PART_MATCH, MIN_PART_DAYS = 50, 4
PARTS = ("A", "B")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"SENTAUD refuses to write {p}")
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


def ts(s: str | None) -> datetime | None:
    if not s:
        return None
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def floor_hour(t: datetime) -> datetime:
    return t.replace(minute=0, second=0, microsecond=0)


# ============================================================================ inference helpers (pure; unit-tested)
def day_draw_index(days, B: int = N_BOOT, seed: int = SEED):
    """Yields B index arrays: UTC days drawn with replacement (all rows of each drawn day)."""
    g = np.asarray(days)
    if len(g) == 0:
        return
    u, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(len(u), size=len(u))
        yield np.concatenate([order[bounds[k]:bounds[k + 1]] for k in pick])


def q05_q95(draws) -> tuple[float | None, float | None]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None, None
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def registry_patch() -> dict:
    """record() checks ids against the working-tree registry, which lags origin; read origin's copy (SENTAUD_REGISTRY, a
    file written from `git show origin/main:research/hypotheses.yaml`) and patch the lookup in memory only."""
    import yaml

    from ai_trader.research import hypotheses as Hy

    env = os.environ.get("SENTAUD_REGISTRY")
    if not env:
        return Hy.registry()
    reg = yaml.safe_load(open(env, encoding="utf-8").read())["hypotheses"]
    Hy.registry = lambda: reg
    return reg


def diary(kind: str, title: str, body: str, hyps=(), tags=("SENTAUD",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as Dy

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = Dy.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as Hy

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "SENTAUD")
    m.setdefault("version", VERSION)
    row = Hy.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
