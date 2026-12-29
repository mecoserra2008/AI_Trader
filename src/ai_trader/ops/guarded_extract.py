"""Run a research extractor only when the data drive has room (DCHK-9 D-DISK-1, 2026-12-29).

    python -m ai_trader.ops.guarded_extract [--reserve-gb 1] [--floor-gb 20] <module> [args ...]

e.g. the three forward-read extractors that had no free-disk guard:

    ... governor.py run ... --name repl2b_pegf -- .venv/Scripts/python.exe -W ignore -m ai_trader.ops.guarded_extract ai_trader.research.repl2b.pegf extract
    ... governor.py run ... --name repl_as1f   -- .venv/Scripts/python.exe -W ignore -m ai_trader.ops.guarded_extract ai_trader.research.repl.as1f extract
    ... governor.py run ... --name fwdrep_x    -- .venv/Scripts/python.exe -W ignore -m ai_trader.ops.guarded_extract ai_trader.research.fwdrep.extract

A thin wrapper: repl2b/pegf.py and fwdrep/extract.py are hash-pinned by registered reads (REPL2B_pegf_pins.json,
FWDREP_pins.json) and repl/as1f.py is a registered read's code, so none of them is edited. The wrapper checks free disk
(ops.diskguard: free - reserve >= 20 GB, the stoptail rule) and then runs the module exactly as `python -m <module> args`
would (runpy, run_name '__main__', same argv); its output and exit code are the module's own. Below the floor it runs
nothing, prints one `### WARN <ts> free disk ...` line and exits 3.
"""

from __future__ import annotations

import argparse
import runpy
import sys

from ai_trader.ops import diskguard as DG


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ai_trader.ops.guarded_extract", description=__doc__.split("\n")[0])
    ap.add_argument("--reserve-gb", type=float, default=DG.RESERVE_BYTES / 1e9, help="the job's expected write (default 1)")
    ap.add_argument("--floor-gb", type=float, default=DG.FLOOR_BYTES / 1e9, help="free disk kept after the job (default 20)")
    ap.add_argument("module", help="an ai_trader module run as `python -m <module>`")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if not a.module.startswith("ai_trader."):
        ap.error("only ai_trader.* modules")
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    what = " ".join([a.module, *args])
    chk = DG.check(reserve=a.reserve_gb * 1e9, floor=a.floor_gb * 1e9)
    if not chk.ok:
        print(chk.warn_line(what), flush=True)
        return DG.DISK_EXIT
    sys.argv = [a.module, *args]
    try:
        runpy.run_module(a.module, run_name="__main__", alter_sys=True)
    except SystemExit as e:          # the module's own exit code passes through unchanged
        c = e.code
        if c is None:
            return 0
        if isinstance(c, int):
            return c
        print(c, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
