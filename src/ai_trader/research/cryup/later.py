"""CRYUP later read (frozen at the premise commit). Refuses to run before its read date and records one clean_holdout row.

MEC-CRYEQ-UP-L   MEC-CRYEQ-UP's statistic (stats.up_cell: D_up on BTC up-stress days, the calibrated rule with the read period's own
                 ordinary-day shift null) on the NYSE days of calendar 2027 (BTC-USD UTC day, QQQ adjusted close-to-close from
                 cotx/raw as refreshed by a user-approved daily refresh); read on or after 2028-01-10. Inconclusive (data-failed)
                 when QQQ's last row is before 2027-12-20 or fewer than 10 up-stress days exist.
"""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from . import common as C
from . import data as D
from . import stats as S


def read_up_l(now_ms: int | None = None, record: bool = False) -> dict:
    now = datetime.fromtimestamp(now_ms / 1000, UTC) if now_ms is not None else datetime.now(UTC)
    if now < datetime.fromisoformat(C.LATER_UP_READ).replace(tzinfo=UTC):
        raise SystemExit(f"MEC-CRYEQ-UP-L reads on or after {C.LATER_UP_READ}")
    lo, hi = C.LATER_UP
    p = D.pairs("QQQ", C.K_UP).filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
    last = p["ds"].max() if p.height else None
    ok_data = bool(last is not None and last >= "2027-12-20" and int(p["ustress"].sum()) >= 10)
    cell = (S.up_cell(p["ds"].to_list(), p["ustress"].to_numpy(), p["dstress"].to_numpy(), p["up"].to_numpy(), p["down"].to_numpy(), C.SEED + 901)
            if ok_data else {"pass": False, "contra": False})
    v = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
    out = {"id": "MEC-CRYEQ-UP-L", "last_row": last, "data_ok": ok_data, "cell": cell, "verdict": v}
    if record:
        C.record("MEC-CRYEQ-UP-L", "clean_holdout", v, {**cell, "data_ok": ok_data, "last_row": last}, note="CRYUP later read (cryup.later.read_up_l)")
    return out
