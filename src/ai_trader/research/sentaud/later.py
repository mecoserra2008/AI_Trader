"""SENTAUD IP-1 later reads (frozen with the registration; read once).

- H-AUD-SENT-CLOCK-L: AUD-SENT-CLOCK's frozen statistic (run.clock_cell, the same units rule) on labels replayed at the
  desk cadence with E in [2027-01-01, 2027-02-28 12:00]; Part A' = January, Part B' = February; store items with seen_ts
  before 2027-03-01 00:00; tickers = the union of tickers on archived cards with as_of in the window (the frozen 186-ticker
  list if none). Refuses before 2027-03-08.
- H-AUD-TONE-LLM-L: AUD-TONE-LLM's frozen statistic (2-class sign kappa where both are non-neutral; run.tone_cell) on RSS
  headlines first seen after 2026-12-29 00:00 whose SENT tuples were extracted by the pinned extractor (prompt_version
  sent-session-v1, prompt_sha256 as in data/research/sent_llm/forward_from.json) after 2026-12-29; Part A' / B' split at
  the median day; read once when >= 300 such headlines are matched. Blocked today: tuple extraction stopped 2026-12-21.
  Nothing here calls a model; it only reads tuples that the desk's own pipeline writes.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sentaud.later clock|tone
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

from . import common as C

CLOCK_READ = datetime(2027, 3, 8, tzinfo=UTC)
CLOCK_FROM = datetime(2027, 1, 1, tzinfo=UTC)
CLOCK_TO = datetime(2027, 2, 28, 12, tzinfo=UTC)
CLOCK_SPLIT_L = datetime(2027, 2, 1, tzinfo=UTC)
CLOCK_CUT = datetime(2027, 3, 1, tzinfo=UTC)
TONE_FROM = datetime(2026, 12, 29, tzinfo=UTC)
PROMPT_VERSION = "sent-session-v1"
PROMPT_SHA = "1d0c25309e23f6f4edac6649c55ca70e52a718f1c78b7e8aaf27df892e320531"


def read_clock(now: datetime | None = None) -> dict:
    from ai_trader.core.time import now as _now

    from . import data as D
    from . import events as EV
    from . import run as R

    t = now or _now()
    if t < CLOCK_READ:
        raise SystemExit(f"H-AUD-SENT-CLOCK-L reads on or after {CLOCK_READ.date()}")
    store = D.Store()
    snaps = D.snapshots(until=CLOCK_CUT)
    ev = D.evidence_hours(store, snaps, D.parse_collect_log(), cut=CLOCK_CUT)
    win = [s for s in snaps if CLOCK_FROM <= s["as_of"] < CLOCK_CUT]
    tickers = EV.archive_tickers(win) or EV.archive_tickers(D.snapshots())
    times = EV.grid_times(ev, start=CLOCK_FROM.replace(minute=9), end=CLOCK_TO)
    labels = EV.grid_labels(store, times, tickers, D.collected_since())
    U = [u for u in EV.clock_units(store, labels, ev, split=CLOCK_SPLIT_L) if u["known"]]
    for u in U:
        u["hit"] = int(EV.hit_of(store, u, cut=CLOCK_CUT)[2])
    res = {"parts": {}}
    for p in C.PARTS:
        S = [u for u in U if u["part"] == p and u["group"] in ("rising", "flat")]
        res["parts"][p] = R.clock_cell([u["hit"] for u in S], [u["group"] == "rising" for u in S], [u["hour"] for u in S], [u["day"] for u in S])
    a, b = res["parts"]["A"], res["parts"]["B"]
    res["verdicts"] = dict(zip(("A", "B", "overall"), C.two_seg(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    C.save("later_clock.json", res)
    return res


def read_tone() -> dict:
    import numpy as np
    import polars as pl

    from . import data as D
    from . import events as EV
    from . import run as R

    t_all = D.tuples()
    if t_all.height == 0:
        raise SystemExit("H-AUD-TONE-LLM-L: no tuples")
    t_new = t_all.filter((pl.col("extracted_ts") > TONE_FROM) & (pl.col("prompt_version") == PROMPT_VERSION) & (pl.col("prompt_sha256") == PROMPT_SHA))
    store = D.Store()
    U = [u for u in EV.tone_units(store, t_new) if u["seen"] >= TONE_FROM]
    if len(U) < C.MIN_MATCH:
        raise SystemExit(f"H-AUD-TONE-LLM-L blocked: {len(U)} matched headlines with new pinned tuples (needs {C.MIN_MATCH})")
    a = EV.cls3([u["tone"] for u in U], C.TONE_NEUTRAL)
    b = EV.cls3([u["pol"] for u in U], C.POL_NEUTRAL)
    day = np.array([u["day"] for u in U])
    split = sorted(day.tolist())[len(day) // 2]
    nn = (a != 0) & (b != 0)
    res = {"split_day": split, "n": len(U), "parts": {}}
    for p in C.PARTS:
        m = ((day < split) if p == "A" else (day >= split)) & nn
        res["parts"][p] = R.tone_cell(a[m], b[m], day[m])
    a_, b_ = res["parts"]["A"], res["parts"]["B"]
    res["verdicts"] = dict(zip(("A", "B", "overall"), C.two_seg(a_["pass"], a_["fail"], b_["pass"], b_["fail"]), strict=True))
    C.save("later_tone.json", res)
    return res


if __name__ == "__main__":
    print({"clock": read_clock, "tone": read_tone}[sys.argv[1]]())
