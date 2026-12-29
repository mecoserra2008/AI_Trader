"""D-TCAL-2 step (1): reproduce OPTMS's real-hourly-median / TCAL v1 ratios on the 13 Tardis days.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal2.repro   -> data/research/tcal2/repro.json
Calls optms.repro.tardis_check() in memory (the tick files are read one coin-day at a time, read only; nothing is written
under data/research/optms). Refuses (exit 1) if either coin's 7-day ATM ratio differs from the report by > 0.02.
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.tcal2 import common as C

PUBLISHED = {"BTC": 0.62, "ETH": 0.45}       # research/reports/optms_2026-12-29.md, Tardis check table
TOL = 0.02


def check(got: dict) -> dict:
    out = {c: {"published": PUBLISHED[c], "reproduced": got[c], "abs_diff": abs(got[c] - PUBLISHED[c])} for c in C.COINS}
    out["ok"] = all(out[c]["abs_diff"] <= TOL for c in C.COINS)
    return out


def run() -> dict:
    from ai_trader.research.optms import repro as R

    t = R.tardis_check()
    got = {c: float(t[c]["cell_med_half_over_qhat"]) for c in C.COINS}
    res = {"check": check(got), "tardis_days": [str(d) for d in R.TARDIS_DAYS],
           "per_coin": {c: t[c] for c in C.COINS}, "per_day": t["per_day"]}
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "repro.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["check"]))
    sys.exit(0 if r["check"]["ok"] else 1)
