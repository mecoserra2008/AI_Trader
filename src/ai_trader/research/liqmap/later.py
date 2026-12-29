"""LIQMAP later reads (IP-1), frozen with the registration. Each read reruns the registered code on new data, unchanged,
with only the window, the parts and the output directory swapped (data/research/liqmap/later/<id>/):

- H-AUD-LQMAP-CAL-L / H-AUD-LQMAP-NET-L / H-MEC-LQ-OIDROP-L: data 2027-01-01 .. 2027-03-01 (Part A = January, Part B =
  February), read once, on or after 2027-03-08. NET-L's replayable events are BTCUSDT's (the only symbol whose 1h OI the lake
  keeps) unless 1h OI of other printed symbols is recorded by then.
- H-AUD-LQ3-DECAY-L: the first LQ3 map(s) with as_of after 2026-12-09 15:00 (a refresh, the desk's call), ages 0-20 days,
  pooled; read once, 21 days after the newest such map, if one exists by 2027-06-30 (else void).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.liqmap.later cal|oidrop|decay
"""

from __future__ import annotations

import json
import sys

from . import common as C
from . import data as D

START = C.ms(2027, 1, 1)
END = C.ms(2027, 3, 1)
LQ3_AFTER = C.ms(2026, 12, 9, 15)


def configure(name: str, start: int = START, end: int = END) -> None:
    """Swap the window, the parts and the output directory (process-local; the shared dedupe function's window too)."""
    from ai_trader.research.liqgate import common as LC

    C.OUT = C.ROOT / "data" / "research" / "liqmap" / "later" / name
    C.CAP = C.OUT / "append"
    C.AS_OF, C.LIQ_START = end, start
    LC.AS_OF, LC.LIQ_START = end, start
    mid = C.ms(2027, 2, 1) if (start, end) == (START, END) else (start + end) // 2 // C.DAY * C.DAY
    C.MONTH_PARTS = {"A": (start, mid), "B": (mid, end)}
    C.SNAP_PARTS = dict(C.MONTH_PARTS)


def refreshed_maps() -> dict:
    """LQ3 map directories (data/research/lq2/site*) whose as_of is after the 2026-12-09 map."""
    out = {}
    for d in sorted(C.LQ2.glob("site*")):
        f = d / "index.json"
        if not f.is_file():
            continue
        ix = json.loads(f.read_text(encoding="utf-8"))
        if int(ix["as_of"]) > LQ3_AFTER:
            syms = {}
            for g in sorted((d / "data").glob("*.json")):
                m = json.loads(g.read_text(encoding="utf-8"))
                syms[m["symbol"]] = m
            out[d.name] = {"as_of": int(ix["as_of"]), "symbols": syms}
    return out


def build_common() -> None:
    D.build_liq(force=True)
    D.build_flow(force=True)
    D.build_maps(force=True)


def read(which: str) -> dict:
    from . import run as R

    if which in ("cal", "net"):
        configure("H-AUD-LQMAP-CAL-L")
        build_common()
        from . import cal

        cal.build_events(force=True)
        r = R.run_cal()
        return R.run_net() if which == "net" else r          # NET-L reads CAL-L's events (same directory)
    if which == "oidrop":
        configure("H-MEC-LQ-OIDROP-L")
        build_common()
        from . import oidrop

        oidrop.build_bars(force=True)
        return R.run_oidrop()
    if which == "decay":
        M = refreshed_maps()
        if not M:
            raise SystemExit("H-AUD-LQ3-DECAY-L: no refreshed LQ3 map yet (void if none by 2027-06-30)")
        first = min(v["as_of"] for v in M.values())
        configure("H-AUD-LQ3-DECAY-L", start=first // C.H1 * C.H1, end=max(v["as_of"] for v in M.values()) + 21 * C.DAY)
        D.lq3_maps = lambda: M
        from . import decay

        decay.PARTS = {f"M{i}": k for i, k in enumerate(sorted(M))}
        build_common()
        decay.build_hours(force=True)
        return R.run_decay()
    raise SystemExit(f"unknown later read {which}")


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read(sys.argv[1])), indent=1)[:4000])
