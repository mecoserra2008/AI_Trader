"""PAYSCAN table: every row summarised the same way, the D-PAY-R screen, and a markdown rendering.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name payscan -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.payscan.table      # -> data/research/payscan/table.json, table.md
"""

from __future__ import annotations

import math
import sys
import time

from ai_trader.research.payscan import common as C

MODULES = ("funding", "basis", "options", "venue", "cascade", "maker", "trend")


def build() -> dict:
    import importlib

    res = {"rows": {}, "descriptive": {}, "timing": {}}
    for m in MODULES:
        t0 = time.time()
        mod = importlib.import_module(f"ai_trader.research.payscan.{m}")
        out = mod.rows()
        rows, desc = (out if isinstance(out, tuple) else (out, {}))
        for r in rows:
            res["rows"][r.id] = C.summarize(r)
        res["descriptive"].update(desc)
        res["timing"][m] = round(time.time() - t0, 1)
        print(m, [r.id for r in rows], res["timing"][m], flush=True)
    scr = [s for s in res["rows"].values() if s.get("screened") and "screen" in s]
    n_cells = sum(1 for s in scr if s["screen"]["status"] != "UNSCREENABLE") + sum(
        1 for s in scr for v in s.get("subrows", {}).values() if v.get("status") not in ("TOO-FEW", "UNSCREENABLE"))
    res["screen_summary"] = {
        "rows_screened": len(scr), "cells": n_cells, "expected_false_clears_under_null": round(n_cells * 0.05, 1),
        "clears": [s["id"] for s in scr if s["screen"]["status"] == "CLEARS"],
        "watch": [s["id"] for s in scr if s["screen"]["status"] == "WATCH"],
        "unscreenable": [s["id"] for s in scr if s["screen"]["status"] == "UNSCREENABLE"],
        "subrow_clears": [f"{s['id']}|{k}" for s in scr for k, v in s.get("subrows", {}).items() if v.get("status") == "CLEARS"],
        "subrow_watch": [f"{s['id']}|{k}" for s in scr for k, v in s.get("subrows", {}).items() if v.get("status") == "WATCH"]}
    C.jdump(res, C.out("table.json"))
    C.out("table.md").write_text(markdown(res), encoding="utf-8")
    return res


def _f(x, k=2, scale=1.0):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x * scale:+.{k}f}"


def markdown(res: dict) -> str:
    L = ["| row | class | unit | IS n | IS gross | IS cost | IS margin [80 %] | after cash (C-cash/L) | per unit risk (IS margin) | HO n | HO margin | half-life (steps) | break-even hold (d) | screen |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, s in res["rows"].items():
        a, b = s["IS"], s["HO"]
        sc = s.get("screen", {}).get("status", "info")
        fail = ",".join(s.get("screen", {}).get("failed", []))
        L.append(f"| {rid} | {s['class']} | {s['unit']} | {a.get('n', 0)} | {_f(a.get('gross'), 5)} | {_f(a.get('cost'), 5)} | "
                 f"{_f(a.get('margin'), 5)} [{_f(a.get('margin_lo'), 5)}, {_f(a.get('margin_hi'), 5)}] | "
                 f"{_f(a.get('screen_mean'), 5) if s['class'] in ('C-cash', 'L') else '-'} | {_f(a.get('risk_margin'), 2)} | "
                 f"{b.get('n', 0)} | {_f(b.get('margin'), 5)} | {_f(s['persistence']['half_life_steps'], 1)} | "
                 f"{_f(s['persistence']['breakeven_hold_days'], 1)} | {sc}{(' (' + fail + ')') if fail else ''} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "regimes":
        C.build_regimes()
    else:
        build()
