"""Run DCHK6 checks and write data/research/dchk6/<id>.json.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name dchk6_<group> -- \\
        .venv/Scripts/python.exe -m ai_trader.research.dchk6.run <group> [id ...]
groups: exe, mr, frh, all. Optional ids restrict the group.
"""

from __future__ import annotations

import os
import sys
import time
import traceback

os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from ai_trader.research.dchk6 import common as C  # noqa: E402


def _run(cid: str, fn, only: set[str]) -> None:
    if only and cid not in only:
        return
    t = time.time()
    try:
        r = fn()
    except Exception as e:  # noqa: BLE001 - recorded as a gap with the reason
        r = {"result": "gap", "bug": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    r["runtime_s"] = round(time.time() - t, 1)
    C.save(cid, r)
    print(f"{cid}: {r.get('result')} bug={r.get('bug')} premise={r.get('premise')} ({r['runtime_s']} s)", flush=True)


def exe(only: set[str]) -> None:
    from ai_trader.research.dchk6 import exe as E

    for cid, fn in [("D-EXE-3", E.d_exe_3), ("D-EXE-4", E.d_exe_4), ("D-EXE-5", E.d_exe_5), ("D-EXE-8", E.d_exe_8), ("D-EXE-9", E.d_exe_9),
                    ("D-EXE-10", E.d_exe_10), ("D-EXE-11", E.d_exe_11), ("D-EXE-12", E.d_exe_12), ("D-EXE-13", E.d_exe_13), ("D-EXE-14", E.d_exe_14),
                    ("D-EXE-15", E.d_exe_15), ("D-EXE-16", E.d_exe_16), ("D-EXE-17", E.d_exe_17), ("D-EXE-18", E.d_exe_18), ("D-EXE-19", E.d_exe_19),
                    ("D-EXE-20", E.d_exe_20), ("D-EXE-21", E.d_exe_21), ("D-EXE-22", E.d_exe_22), ("D-EXE-23", E.d_exe_23)]:
        _run(cid, fn, only)
    need_sc = not only or only & {"D-EXE-1", "D-EXE-2", "D-EXE-6", "D-EXE-7", "D-FRH-5"}
    if need_sc:
        from ai_trader.storage.lake import Lake

        lake = Lake()
        _run("D-EXE-1", lambda: E.d_exe_1(lake), only)
        df = E.scorecard_frame()
        _run("D-EXE-2", lambda: E.d_exe_2(df), only)
        _run("D-EXE-6", lambda: E.d_exe_6(df, lake), only)
        _run("D-EXE-7", lambda: E.d_exe_7(df), only)


def mr(only: set[str]) -> None:
    from ai_trader.research.dchk6 import mr as M

    for cid, fn in M.CHECKS:
        _run(cid, fn, only)


def frh(only: set[str]) -> None:
    from ai_trader.research.dchk6 import frh as F

    for cid, fn in F.CHECKS:
        _run(cid, fn, only)


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "all"
    only = set(sys.argv[2:])
    for name, f in (("exe", exe), ("mr", mr), ("frh", frh)):
        if g in (name, "all"):
            f(only)
