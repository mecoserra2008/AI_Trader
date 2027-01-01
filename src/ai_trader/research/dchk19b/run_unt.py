"""D-KNOWNTS-RERUN: UNTESTED-1's frozen code (registered 654c89f, as_of 2026-12-29 12:00) under the wrapper, views B0 (plain
re-run), B (as-run cut at the original output time), W and D (both with the same cut). One sub-programme per process:

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name knowts --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk19b.run_unt analogs|events|pan6|flow

The frozen modules' own writes are redirected to data/research/dchk19b/unt/ (analogs.run's file write is avoided by calling
its three lines: build -> walk -> stats). Output: data/research/dchk19b/unt_<part>.json.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import UTC, datetime

from . import common as C
from . import wrap as Wr

UNT = C.ROOT / "data" / "research" / "untested1"
# original output times (file mtimes of the frozen outputs, UTC): the as-run cut
CUT = {"analogs": datetime(2026, 12, 29, 3, 10, 30, tzinfo=UTC), "events": datetime(2026, 12, 29, 3, 15, 7, tzinfo=UTC),
       "pan6": datetime(2026, 12, 29, 3, 13, 35, tzinfo=UTC), "flow": datetime(2026, 12, 29, 3, 12, 40, tzinfo=UTC)}
FROZEN = {"analogs": "an_results.json", "events": "events_results.json", "pan6": "pan6_results.json", "flow": "flow_results.json"}
VIEWS = (("B0", "B", False), ("B", "B", True), ("W", "W", True), ("D", "D", True), ("Da", "Da", True))
DEFAULT = ("B0", "B", "W", "D")


def _no_write(*_a, **_k):
    return None


def _redirect_guard(p):
    q = C.OUT / "unt" / "scratch" / p.name
    return C.guard(q)


def one(part: str) -> dict:
    if part == "analogs":
        from ai_trader.research.untested1 import analogs as A

        sv = A.build()
        w = A.walk(sv)
        return {"origins": w.height, "H-AN1": A.stats_an1(w), "H-AN2": A.stats_an2(w)}
    if part == "events":
        from ai_trader.research.untested1 import events as E

        s3 = E.h_s3()
        vc = E.h_vc()
        return {"H-S3": s3, "H-VC7": vc["H-VC7"], "last_bar": vc["last_bar"], "vector_events_fwd": vc["vector_events_fwd"]}
    if part == "pan6":
        from ai_trader.research.untested1 import pan6 as P

        P.save_json = _no_write
        r = P.run()
        return {k: r[k] for k in ("rows", "last", "per_sector", "n_is_pass", "n_ho_pass", "n_is_neg", "verdict", "decisive_p")}
    if part == "flow":
        from ai_trader.research.untested1 import flow as F

        F.save_json = _no_write
        F.guard = _redirect_guard
        r = F.run()
        f1 = {k: v for k, v in r["H-F1"].items() if k != "per_symbol"}
        return {"coverage": r["coverage"], "H-F3": r["H-F3"], "H-F1": f1, "H-F4": r["H-F4"]}
    raise SystemExit(part)


def run(part: str, names=DEFAULT) -> dict:
    """Views `names` (a later call with other names merges into the same JSON; 'Da' is the arm used when D is refused)."""
    Wr.install()
    cut = int(CUT[part].timestamp() * 1000)
    p = C.OUT / f"unt_{part}.json"
    out = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"part": part, "cut": CUT[part], "views": {}, "counts": {}, "secs": {}}
    for name, mode, use_cut in VIEWS:
        if name not in names:
            continue
        Wr.set_mode(mode, cut if use_cut else None)
        t0 = time.time()
        C.log(part, name, "start")
        try:
            out["views"][name] = C.jsonable(one(part))
        except AssertionError as e:          # the frozen code refuses this view's input (reported, not fatal)
            out["views"][name] = {"refused_by_frozen_code": f"AssertionError: {e}"}
        out["secs"][name] = round(time.time() - t0, 1)
        out["counts"][name] = {k: v for k, v in Wr.counts().items() if k.startswith(f"{mode}:")}
        Wr.STATE["counts"].clear()
        gc.collect()
        C.log(part, name, "done", out["secs"][name])
        C.save(f"unt_{part}.json", out)      # partial saves: a cut job keeps its finished views
    out["frozen"] = json.loads((UNT / FROZEN[part]).read_text(encoding="utf-8"))
    C.save(f"unt_{part}.json", out)
    return out


if __name__ == "__main__":
    run(sys.argv[1], tuple(sys.argv[2:]) or DEFAULT)
