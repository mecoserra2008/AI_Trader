"""LQFOLLOW later read AUD-LQMAP-MMR-L (IP-1), frozen with the registration. It reruns the registered pipeline unchanged
on snapshots of 2027-01-01 .. 2027-03-01 (Part A = January, Part B = February), with only the window, the parts and the
output directory swapped (data/research/lqfollow/later/AUD-LQMAP-MMR-L/). Read once, on or after 2027-03-08.

Inputs at the read: the archived geometry.json snapshots; lake liquidations and flow_1m (deduplicated and coverage-masked
with LIQGATE's frozen rule via liqmap.data, into this read's directory); BTCUSDT from the lake's 1h bars and OI; other
symbols from the LQ2 cache as it stands at the read (copied with sha256), replayable only where the cache covers the
snapshot (the LQ2 site refresh is the desk's / user's job; without one only BTCUSDT replays and the gate decides); own
margins from the LQ2 site snapshots built at or before each snapshot. Same rule: a part passes iff lb95(Delta) > 0, p <
0.05 and Delta >= 0.10; fails iff ub95 < 0.10; >= 30 matched events per version and >= 5 days per part, else void.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -m ai_trader.research.lqfollow.later
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from . import common as C

HID = "AUD-LQMAP-MMR-L"
START = C.ms(2027, 1, 1)
END = C.ms(2027, 3, 1)
MID = C.ms(2027, 2, 1)
READ_DATE = C.ms(2027, 3, 8)


def configure(now_ms: int | None = None) -> None:
    """Refuse before the read date; swap window, parts and output directory (process-local)."""
    now_ms = int(datetime.now(UTC).timestamp() * 1000) if now_ms is None else now_ms
    if now_ms < READ_DATE:
        raise SystemExit(f"{HID}: refuses before {C.iso(READ_DATE)}")
    from ai_trader.research.liqgate import common as LGC
    from ai_trader.research.liqmap import common as LMC

    from . import data as D

    d = C.OUT / "later" / HID
    C.OUT = d
    C.LIQMAP_OUT = d
    C.CAP = d / "append"
    C.AS_OF = END
    C.PARTS = {"A": (START, MID), "B": (MID, END)}
    D.INPUTS = d / "inputs"
    LMC.OUT, LMC.AS_OF, LMC.LIQ_START = d, END, START
    LGC.AS_OF, LGC.LIQ_START = END, START


def read(now_ms: int | None = None) -> dict:
    configure(now_ms)
    from ai_trader.research.liqmap import data as LD

    from . import data as D
    from . import hours as Hr
    from . import maps as M
    from . import run as R

    LD.build_liq(force=True)
    LD.build_flow(force=True)
    D.freeze_inputs()
    M.build(force=True)
    df, skips = Hr.build(force=True)
    y = Hr.y_table()
    res = {"id": HID, "window": [C.iso(START), C.iso(END)], "skips": skips, "arms": {}}
    for arm, v in Hr.ARMS.items():
        md = Hr.attach_d(Hr.match(Hr.sample(df, arm)), y)
        md.write_parquet(C.out(f"matched_{arm}_d.parquet"))
        res["arms"][arm] = R.arm_stats(md, v)
    a, b = res["arms"]["own"]["A"], res["arms"]["own"]["B"]
    res["verdict"] = dict(zip(("A", "B", "overall"), C.two_part(a["pass"], a["fail"], b["pass"], b["fail"]), strict=True))
    C.save("res_later.json", res)
    return res


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read()), indent=1)[:4000])
    sys.exit(0)
