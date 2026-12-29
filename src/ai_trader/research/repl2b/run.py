"""REPL-2b runs (after registration). RB-1: refuses unless every premise part passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots light --threads 1 --name repl2b_<step> --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl2b.run fread|rsf|lq4f|wick
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.repl2b import common as C
from ai_trader.research.repl2b import premise as P

SPLIT_LQ4F = C.ms(2026, 12, 20)          # registered: Part A < 2026-12-20 00:00 UTC <= Part B (premise count: 103 / 232 events)


def main(step: str) -> dict:
    P.gate()
    if step == "fread":
        from ai_trader.research.repl2b import freadbn

        return freadbn.study(P.filler_infos())
    if step == "rsf":
        from ai_trader.research.repl2b import rsfbn

        return rsfbn.study(P.filler_infos())
    if step == "lq4f":
        from ai_trader.research.repl2b import lq4fx

        return lq4fx.study(SPLIT_LQ4F)
    if step == "wick":
        import polars as pl

        from ai_trader.research.repl2b import wick

        return wick.study(pl.read_parquet(C.OUT / "wick_units.parquet"))
    raise SystemExit(f"unknown step {step}")


if __name__ == "__main__":
    print(json.dumps(C.jsonable(main(sys.argv[1])), indent=1)[:6000])
