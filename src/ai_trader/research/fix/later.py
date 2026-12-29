"""H-FIX-1L: the later out-of-sample read of H-FIX-1 with frozen code (registered 8f5ec88).

Read once, on or after 2027-07-15, on confirmed cap-gated interval-switch events with tau in [2026-12-18 16:00, 2027-06-30)
UTC. It needs a refreshed Bybit funding history for all USDT linear perps incl. closed ones in data/research/altwk/raw/funding
(the user decides whether to download or collect it; nothing here downloads). The module refuses before the date, refuses if
the funding files do not reach the window end + 24 h, and refuses with fewer than 60 events (then re-read at 60 events or on
2027-12-31, whichever first, with the window extended to the last complete day).

    .venv/Scripts/python.exe -m ai_trader.research.fix.later [--data-end-ms N]      # prints the read; record() is separate
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.fix import common as C
from ai_trader.research.fix import study as S

READ_ON_OR_AFTER = date(2027, 7, 15)
FINAL_DATE = date(2027, 12, 31)
W0 = C.ms(2026, 12, 18, 16)
W1 = C.ms(2027, 6, 30)
MIN_EVENTS = 60


def events(w0: int, w1: int, data_end: int) -> pl.DataFrame:
    rows = []
    for p in sorted(C.ALTF.glob("*.parquet")):
        ts, r = S.funding(p.stem)
        for ev in S.raw_events(p.stem, ts, r):
            if ev["tau"] is None or not (w0 <= ev["tau"] < w1) or ev["tau"] + S.H24 > data_end:
                continue
            sm, _ = S.window_sum(ts, r, ev["tau"], ev["tau"] + S.H24)
            rows.append({**ev, "P24": float(np.sign(ev["r_tau"])) * sm, "F": abs(ev["r_tau"]) * 1440 / ev["m_prev"]})
    if not rows:
        return pl.DataFrame()
    E = pl.DataFrame(rows, infer_schema_length=None).with_columns((pl.col("t_on") // C.DAY).alias("on_day"))
    E = E.with_columns(pl.len().over(["on_day", "m_prev", "m_new"]).alias("batch_n"))
    E = E.filter((pl.col("r_prev").abs() >= S.CAP) & (pl.col("batch_n") < S.BATCH) & (pl.col("r_tau") != 0))
    return E.with_columns(pl.Series("y", S.clip_log(E["P24"].to_numpy() / E["F"].to_numpy())), (pl.col("tau") // C.DAY).alias("day"))


def read(data_end: int, today: date | None = None) -> dict:
    today = today or datetime.now(UTC).date()
    if today < READ_ON_OR_AFTER:
        raise SystemExit(f"H-FIX-1L is read on or after {READ_ON_OR_AFTER}; today is {today}")
    w1 = W1
    if data_end < W1 + S.H24:
        raise SystemExit("the funding files do not reach 2027-07-01 00:00 UTC: refresh data/research/altwk/raw/funding first (user decision)")
    E = events(W0, w1, data_end)
    if E.height < MIN_EVENTS:
        if today < FINAL_DATE:
            w1 = data_end - S.H24                       # extended window: read at 60 events or on 2027-12-31
            E = events(W0, w1, data_end)
        if E.height < MIN_EVENTS and today < FINAL_DATE:
            raise SystemExit(f"only {E.height} events; the read needs {MIN_EVENTS} (or 2027-12-31)")
    b = S.boot(E["y"].to_numpy(), E["day"].to_numpy(), "median", math.log(2.0))
    v = "supports" if (b["stat"] is not None and b["stat"] > math.log(2.0) and b["p_gt"] < 0.05) else \
        "contradicts" if (b["p_lt"] is not None and b["p_lt"] < 0.05) else "inconclusive"
    return {"id": "H-FIX-1L", "segment": "clean_holdout", "verdict": v, "boot": b, "n_events": E.height,
            "window": [datetime.fromtimestamp(W0 / 1000, UTC).isoformat(), datetime.fromtimestamp(w1 / 1000, UTC).isoformat()]}


if __name__ == "__main__":
    de = int(sys.argv[sys.argv.index("--data-end-ms") + 1]) if "--data-end-ms" in sys.argv else 0
    print(json.dumps(C.jsonable(read(de)), indent=1, default=str))
