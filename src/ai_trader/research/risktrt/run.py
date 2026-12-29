"""RISKTRT runs (after registration). RB-1: refuses unless every premise part passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name risktrt_<step> --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.risktrt.run fphi|markgap|fguard
"""

from __future__ import annotations

import json
import sys

import polars as pl

from ai_trader.research.risktrt import common as C
from ai_trader.research.risktrt import premise as P


def main(step: str) -> dict:
    P.gate()
    if step == "fphi":
        from ai_trader.research.risktrt import fphi

        return fphi.study(pl.read_parquet(C.OUT / "fphi_origins.parquet"))
    if step == "markgap":
        from ai_trader.research.risktrt import markgap

        return markgap.study()
    if step == "fguard":
        from ai_trader.research.risktrt import fguard

        return fguard.study()
    raise SystemExit(f"unknown step {step}")


if __name__ == "__main__":
    print(json.dumps(C.jsonable(main(sys.argv[1])), indent=1)[:6000])
