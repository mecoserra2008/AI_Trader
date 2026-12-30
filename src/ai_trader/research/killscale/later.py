"""KILLSCALE IP-1 later read OSA-RSD-ROLL-L (frozen at the premise commit; registered with the block when the premise's holdout
power of OSA-RSD-ROLL is below 0.5).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name killscale_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.later read [--allow-changed]

Refuses before 2027-09-01 00:00 UTC and when a pinned function or the constants changed since the premise (--allow-changed runs
anyway and records every changed pin as a deviation).

Data: trend_sleeves.stream(as_of 2027-09-01 00:00 UTC, start 2020-01-01, walk_start None): the closed trades of both WS16 sleeves
(trend_zoo_ew = spec A, trend_tsmom30 = spec B) with net R as the stream computes it from the lake. Statistic: OSA-RSD-ROLL's frozen
quarter_table / rsd_cell / msle on the quarters 2027Q1 and 2027Q2 (trades entered 2027-01-01 .. 2027-06-30; forecast = the
trailing 365 days' trades closed before each quarter start; expanding = every trade closed before it), B 2,000, seed SEED + 900.
Per spec, L is compared with the 2.5 / 97.5 % range of L simulated with a pseudo forecast window and a pseudo quarter both drawn
from the real forecast window
(osa.null_range / sim_cell, N_SIM 2,000; the parent's holdout rule after its PS-1(d) amendment). Supports iff both specs are
consistent (L inside [ln 0.8, ln 1.25] and inside the range) and MSLE(trailing) < MSLE(expanding) pooled over the four
spec-quarters; contradicts iff either spec's L lies outside both the band and the range; inconclusive otherwise, with a quarter
of fewer than 10 trades, or (run false) when BTCUSDT has no lake 1h bar opening on or after 2027-08-31. Trades entered in 2027Q2
and still open at the as-of are absent (the read date leaves two months for them to close; disclosed). One clean_holdout row.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import osa as O

L_READ = datetime(2027, 9, 1, tzinfo=UTC)
L_START = datetime(2020, 1, 1, tzinfo=UTC)
L_QS = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC))
L_LAST_BAR = datetime(2027, 8, 31, tzinfo=UTC)
L_SEED = C.SEED + 900
PINS = ("killscale.osa.quarter_table", "killscale.osa.rsd_cell", "killscale.osa.sim_cell", "killscale.osa.null_range", "killscale.osa.boot_L", "killscale.osa.era_L", "killscale.osa.msle",
        "killscale.osa.deff", "killscale.later.read_trades", "killscale.later.statistic", "trend_sleeves.stream", "trend_sleeves.walk",
        "trend_sleeves.net_r", "trend_sleeves.signals_from_frame", "trend_sleeves.compute_signals", "trend_sleeves.path_1h",
        "trend_sleeves._costs", "constants")


def pin_map() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    from . import later as LT

    fns = {"killscale.osa.quarter_table": O.quarter_table, "killscale.osa.rsd_cell": O.rsd_cell, "killscale.osa.sim_cell": O.sim_cell,
           "killscale.osa.null_range": O.null_range, "killscale.osa.boot_L": O.boot_L,
           "killscale.osa.era_L": O.era_L, "killscale.osa.msle": O.msle, "killscale.osa.deff": O.deff, "killscale.later.read_trades": LT.read_trades,
           "killscale.later.statistic": LT.statistic, "trend_sleeves.stream": TS.stream, "trend_sleeves.walk": TS.walk, "trend_sleeves.net_r": TS.net_r,
           "trend_sleeves.signals_from_frame": TS.signals_from_frame, "trend_sleeves.compute_signals": TS.compute_signals,
           "trend_sleeves.path_1h": TS.path_1h, "trend_sleeves._costs": TS._costs}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["constants"] = C.src_sha(C)
    return out


def read_trades(as_of: datetime = L_READ) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    st = TS.stream(as_of, start=L_START, walk_start=None)
    out = {}
    for sp, sleeve in C.SLEEVES.items():
        cl = sorted(st[sleeve]["closed"], key=lambda x: x["entry_ms"])
        out[sp] = (np.array([t["entry_ms"] for t in cl], np.int64), np.array([t["exit_ms"] for t in cl], np.int64), np.array([t["R"] for t in cl], float))
    return out


def statistic(data: dict, B: int = 2000, seed: int = L_SEED) -> dict:
    out = {"cells": {}, "quarters": {}}
    hoq = []
    for si, (sp, (ent, ext, r)) in enumerate(data.items()):
        rows = O.quarter_table(ent, ext, r, 365, list(L_QS))
        out["quarters"][sp] = rows
        if any(not x.get("ok") for x in rows):
            out["cells"][f"{sp}|2027H1"] = {"data_failed": True}
            continue
        out["cells"][f"{sp}|2027H1"] = O.sim_cell(ent, ext, r, rows, O.N_SIM, [seed, si])
        out["cells"][f"{sp}|2027H1"]["ideation_band_cell_reported"] = O.rsd_cell(ent, r, rows, [seed, si, 1], B)
        hoq += rows
    if any(v.get("data_failed") for v in out["cells"].values()):
        out["verdict"] = "inconclusive"
        out["why"] = "a quarter with fewer than 10 trades (or a forecast on fewer than 30)"
        return out
    m_t, m_e = O.msle(hoq, "f"), O.msle(hoq, "e")
    out["msle"] = {"trailing": m_t, "expanding": m_e}
    cells = list(out["cells"].values())
    if any(c["contradicts"] for c in cells):
        out["verdict"] = "contradicts"
    elif all(c["consistent"] for c in cells) and m_t < m_e:
        out["verdict"] = "supports"
    else:
        out["verdict"] = "inconclusive"
    return out


def read(allow_changed: bool = False) -> dict:
    from ai_trader.core.time import now
    from ai_trader.storage.lake import Lake

    if now() < L_READ:
        raise SystemExit(f"OSA-RSD-ROLL-L refuses before {L_READ.isoformat()}")
    pr = C.load("D-KILLSCALE-P.json")
    cur = pin_map()
    changed = sorted(k for k in PINS if pr["pins_later"].get(k) != cur.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"pinned functions changed: {changed}")
    b = Lake().bars("BTCUSDT", "1h", L_READ, start=L_LAST_BAR)
    run_ok = b.height > 0
    res = {"id": "OSA-RSD-ROLL-L", "deviations_changed_pins": changed, "run": run_ok}
    if run_ok:
        res.update(statistic(read_trades()))
    else:
        res["verdict"] = "inconclusive"
    C.save("OSA-RSD-ROLL-L.json", res)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read("--allow-changed" in sys.argv)
