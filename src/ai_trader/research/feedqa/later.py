"""Later read AUD-DVOL-LABEL-L (IP-1: the parent's holdout power is below 0.5): the same agreement rule on the days
2027-01-01 .. 2027-06-30, read once on or after 2027-07-06 (frozen at the premise commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.feedqa.later

Reads the lake through Lake.read_asof at READ_ASOF (2027-07-06 00:00 UTC; no row known later can enter), builds the daily
words with feedqa.data.daily_words (the parent's reader) and applies the parent's cell rule per coin. Writes
data/research/feedqa/later_read.json; the result row is recorded by hand from it.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np

from . import common as C
from . import data as DA

SEG = (date(2027, 1, 1), date(2027, 7, 1))
READ_ASOF = datetime(2027, 7, 6, 0, 0, tzinfo=UTC)
SEED_L = C.SEED + 900
MIN_DAYS = 120


def frames(as_of: datetime):
    import polars as pl

    from ai_trader.storage.lake import Lake

    lake = Lake()
    dv = lake.read_asof("alt_series", as_of, symbols=list(C.COINS), filters={"source": "deribit", "series_id": "dvol_close"})
    sv = pl.concat([lake.read_asof("alt_series", as_of, symbols=list(C.COINS), filters={"source": "deribit_svi", "series_id": "iv_atm_30"})])
    return dv, sv


def cells(words: dict, rng) -> dict:
    out = {}
    for coin in C.COINS:
        r = [x for x in words[coin] if x["ok"]]
        wa, wb = [x["w_dvol"] for x in r], [x["w_svi"] for x in r]
        ag, n = DA.agreement(wa, wb)
        bt = DA.boot_agreement(wa, wb, C.DVOL_BLOCK, C.N_BOOT, rng) if len(r) else np.array([np.nan])
        lb, ub = float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))
        out[coin] = {"days": len(r), "agreement": ag, "n_either": n, "lb95": lb, "ub95": ub,
                     "pass": bool(ag is not None and ag >= C.AGREE_H1 and lb > C.AGREE_H0), "fail": bool(ub < C.AGREE_H1)}
    return out


def verdict(c: dict) -> str:
    if any(v["days"] < MIN_DAYS for v in c.values()):
        return "inconclusive"
    if all(v["pass"] for v in c.values()):
        return "supports"
    if any(v["fail"] for v in c.values()):
        return "contradicts"
    return "inconclusive"


def read(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_ASOF:
        raise SystemExit(f"AUD-DVOL-LABEL-L is read on or after {READ_ASOF.isoformat()}")
    dv, sv = frames(READ_ASOF)
    words = {c: DA.daily_words(dv, sv, c, "iv_atm_30", SEG[0], SEG[1]) for c in C.COINS}
    c = cells(words, np.random.default_rng(SEED_L))
    res = {"segment": [SEG[0], SEG[1]], "read_asof": READ_ASOF, "cells": c, "verdict": verdict(c),
           "run": all(v["days"] >= MIN_DAYS for v in c.values())}
    C.save("later_read.json", res)
    return res


if __name__ == "__main__":
    read()
