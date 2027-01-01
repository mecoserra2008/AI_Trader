"""D-KNOWNTS-RERUN: FEEDQA's frozen code (AUD-DVOL-LABEL, MEC-FNG-PRICE) on its frozen inputs under views B, W, D.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name knowts --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk19b.run_feedqa

The frozen extract (data/research/feedqa/inputs, read at DATA_ASOF 2026-12-30 13:00 and pinned by sha256) is what the
original run read, so no as-run cut is needed. The view is applied to the three frames with wrap.adjust at DATA_ASOF; the
words are rebuilt with feedqa.data.daily_words and scored with feedqa.run.dvol_cells / dvol_verdicts; MEC-FNG-PRICE runs
through feedqa.run.fng with data.load_input returning the adjusted frame and the premise's pinned thresholds. Nothing is
written to data/research/feedqa. Output: data/research/dchk19b/feedqa.json.
"""

from __future__ import annotations

import gc
import json
import time

from . import common as C
from . import wrap as Wr

FQ = C.ROOT / "data" / "research" / "feedqa"


def views(mode: str, frames: dict, late) -> dict:
    from ai_trader.research.feedqa import common as FC

    out, cnt = {}, {}
    for k, df in frames.items():
        c: dict = {}
        from collections import defaultdict

        c = defaultdict(int)
        out[k] = Wr.adjust(df, "alt_series", FC.DATA_ASOF, mode, late, None, c)
        cnt[k] = dict(c)
    return out, cnt


def usable_live(words: dict) -> dict:
    """Usable ('ok') days per coin from 2026-11-15 (the live phase) and in the holdout."""
    return {c: {"ho_ok": sum(1 for x in w if x["ok"] and x["day"] >= "2026-07-01"),
                "live_ok": sum(1 for x in w if x["ok"] and x["day"] >= "2026-11-15"),
                "live_days": sum(1 for x in w if "2026-11-15" <= x["day"] <= "2026-12-30")} for c, w in words.items()}


def run() -> dict:
    import polars as pl

    from ai_trader.research.feedqa import common as FC
    from ai_trader.research.feedqa import data as DA
    from ai_trader.research.feedqa import run as R

    late = Wr.load_late()["alt_series"]
    frames = {k: pl.read_parquet(FQ / "inputs" / f"{k}.parquet") for k in ("dvol", "svi", "fng")}
    premise = json.loads((FQ / "premise.json").read_text(encoding="utf-8"))
    frozen_words = json.loads((FQ / "words_daily.json").read_text(encoding="utf-8"))
    out = {"data_asof": FC.DATA_ASOF, "views": {}, "counts": {}, "secs": {}}
    for mode in C.MODES:
        t0 = time.time()
        C.log("feedqa", mode)
        fr, cnt = views(mode, frames, late)
        words = {c: DA.daily_words(fr["dvol"], fr["svi"], c) for c in FC.COINS}
        cells = R.dvol_cells(words)
        v = {"AUD-DVOL-LABEL": {"cells": cells, "verdict": R.dvol_verdicts(cells), "usable": usable_live(words)}}
        if mode == "B":
            v["AUD-DVOL-LABEL"]["words_equal_frozen"] = words == frozen_words
        keep = DA.load_input
        DA.load_input = lambda k, _fr=fr: _fr[k]
        try:
            v["MEC-FNG-PRICE"] = R.fng(premise)
        finally:
            DA.load_input = keep
        out["views"][mode] = C.jsonable(v)
        out["counts"][mode] = cnt
        out["secs"][mode] = round(time.time() - t0, 1)
        del fr, words
        gc.collect()
        C.save("feedqa.json", out)
    out["frozen"] = json.loads((FQ / "res_feedqa.json").read_text(encoding="utf-8"))
    C.save("feedqa.json", out)
    return out


if __name__ == "__main__":
    run()
