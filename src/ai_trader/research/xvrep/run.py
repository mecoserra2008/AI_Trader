"""XVREP runs (after registration). RB-1: refuses unless the premise parts passed and the ids are registered.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xvrep_<step> --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvrep.run tpwick
"""

from __future__ import annotations

import json
import sys

import polars as pl

from ai_trader.research.xvrep import common as C
from ai_trader.research.xvrep import premise as P

IDS = ("D-XVREP-0", "H-MEC-TPWICK", "H-REP-FREAD-TF-L")


def require() -> None:
    from ai_trader.research.hypotheses import registry

    P.gate(("tradfi", "tfnew", "xv", "tp", "pit"))
    miss = [i for i in IDS if i not in registry()]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def tpwick() -> dict:
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.xvrep import tpwick as T

    require()
    last = RC.lake_bars("last", None, C.utc(2026, 9, 20), as_of=T.AS_OF)
    mark = RC.lake_bars("mark", None, C.utc(2026, 10, 1), as_of=T.AS_OF)
    df = T.build(last, mark)
    del last, mark
    ref = pl.read_parquet(C.OUT / "tp_units_noout.parquet")
    if ref.height != df.height:
        raise SystemExit(f"units differ from the premise's ({df.height} vs {ref.height})")
    return T.study(df)


if __name__ == "__main__":
    r = {"tpwick": tpwick}[sys.argv[1]]()
    print(json.dumps(C.jsonable(r), indent=1)[:4000])
