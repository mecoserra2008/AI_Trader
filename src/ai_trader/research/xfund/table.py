"""XFUND table: every row summarised with payscan.common.summarize, the D-XFUND-R screen (= D-PAY-R), deflated Sharpe
(information) and a markdown rendering.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xfund -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.xfund.table      # -> data/research/xfund/table.json, table.md
"""

from __future__ import annotations

import math
import time

from ai_trader.research.payscan import common as C
from ai_trader.research.payscan.table import markdown
from ai_trader.research.xfund import data as XD

MODULES = ("xvenue", "cme")


def _refined_null(scr: list[dict]) -> float:
    """Expected false clears counting only cells whose holdout is not thin: rows 0.10 x 0.5, sub-rows 0.0167 x 0.5."""
    e = 0.0
    for s in scr:
        if s["screen"]["status"] != "UNSCREENABLE" and "HO-THIN" not in s["screen"].get("failed", []):
            e += 0.10 * 0.5
        for v in s.get("subrows", {}).values():
            if v.get("status") not in ("TOO-FEW", "UNSCREENABLE") and "HO-THIN" not in v.get("failed", []):
                e += 0.0167 * 0.5
    return e


def _dsr_l(s: dict, n_trials: int) -> dict:
    """DSR for an L row from its per-unit-risk Sharpe (normal returns assumed; information)."""
    from ai_trader.research.carryx.xs import dsr

    sr_ann, n = s["IS"].get("risk_margin"), s["IS"].get("n", 0)
    ppy = s["extra"].get("obs_per_year", 252.0)
    if sr_ann is None or not math.isfinite(sr_ann) or n < 30:
        return {}
    sr = sr_ann / math.sqrt(ppy)
    return {"sr_ann": sr_ann, "n": n, "N": n_trials, "dsr": dsr(sr, n, n_trials, 1.0 / (n - 1), 0.0, 3.0), "assumed": "skew 0, kurtosis 3"}


def build() -> dict:
    import importlib

    from ai_trader.research.ledger import n_trials
    from ai_trader.research.xfund import xvenue as XV

    res = {"rows": {}, "descriptive": {}, "timing": {}}
    objs = {}
    for m in MODULES:
        t0 = time.time()
        mod = importlib.import_module(f"ai_trader.research.xfund.{m}")
        rows, desc = mod.rows()
        for r in rows:
            res["rows"][r.id] = C.summarize(r)
            objs[r.id] = r
        res["descriptive"].update(desc)
        res["timing"][m] = round(time.time() - t0, 1)
        print(m, [r.id for r in rows], res["timing"][m], flush=True)
    scr = [s for s in res["rows"].values() if s.get("screened") and "screen" in s]
    n_cells = sum(1 for s in scr if s["screen"]["status"] != "UNSCREENABLE") + sum(
        1 for s in scr for v in s.get("subrows", {}).values() if v.get("status") not in ("TOO-FEW", "UNSCREENABLE"))
    N = n_trials("CARRY", as_of="2026-12-27") + n_cells
    res["screen_summary"] = {
        "rows_screened": len(scr), "cells": n_cells, "expected_false_clears_under_null": round(n_cells * 0.05, 2),
        "expected_false_clears_refined": round(_refined_null(scr), 2),
        "clears": [s["id"] for s in scr if s["screen"]["status"] == "CLEARS"],
        "watch": [s["id"] for s in scr if s["screen"]["status"] == "WATCH"],
        "unscreenable": [s["id"] for s in scr if s["screen"]["status"] == "UNSCREENABLE"],
        "subrow_clears": [f"{s['id']}|{k}" for s in scr for k, v in s.get("subrows", {}).items() if v.get("status") == "CLEARS"],
        "subrow_watch": [f"{s['id']}|{k}" for s in scr for k, v in s.get("subrows", {}).items() if v.get("status") == "WATCH"],
        "dsr_N": N, "dsr_N_parts": {"CARRY": N - n_cells, "XFUND_cells": n_cells}}
    dsr = {}
    for s in scr:
        r = objs[s["id"]]
        dsr[s["id"]] = XV.dsr_info(r.obs, N) if r.klass == "C-cash" else _dsr_l(s, N)
    res["dsr"] = dsr
    C.jdump(res, XD.out("table.json"))
    XD.out("table.md").write_text(markdown(res), encoding="utf-8")
    for rid, r in objs.items():
        r.obs.write_parquet(XD.out(f"obs_{rid}.parquet"))
    return res


if __name__ == "__main__":
    build()
