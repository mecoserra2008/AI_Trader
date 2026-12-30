"""CRYEQ later reads (frozen at the premise commit). Each read refuses to run before its read date and records one clean_holdout row.

MEC-CRYEQ-STRESS-L   the parent's statistic (stats.stress_cell, the calibrated rule with the read period's own shift null) on the
                     NYSE days of calendar 2027 (BTC-USD UTC day, QQQ adjusted close-to-close from cotx/raw as refreshed by a
                     user-approved daily refresh); read on or after 2028-01-10. Inconclusive (data-failed) when QQQ's last row is
                     before 2027-12-20 or fewer than 10 stress days exist.
MEC-TFPERP-WKBTC-L   the parent's statistic (stats.wk_cell) on QQQUSDT vs BTCUSDT, bars opening on ET dates [2027-01-04, 2027-07-05),
                     lake Bybit LAST 1h as of the read time; read on or after 2027-07-12. Inconclusive (data-failed) with fewer than
                     15 weekends.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S


def _now(now_ms: int | None) -> datetime:
    return datetime.fromtimestamp(now_ms / 1000, UTC) if now_ms is not None else datetime.now(UTC)


def read_stress_l(now_ms: int | None = None, record: bool = False) -> dict:
    now = _now(now_ms)
    if now < datetime.fromisoformat(C.LATER_STRESS_READ).replace(tzinfo=UTC):
        raise SystemExit(f"MEC-CRYEQ-STRESS-L reads on or after {C.LATER_STRESS_READ}")
    lo, hi = C.LATER_STRESS
    p = D.pairs("QQQ", C.K_STRESS).filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
    last = p["ds"].max() if p.height else None
    ok_data = bool(last is not None and last >= "2027-12-20" and int(p["stress"].sum()) >= 10)
    cell = S.stress_cell(p["ds"].to_list(), p["stress"].to_numpy(), p["down"].to_numpy(), p["up"].to_numpy(), C.SEED + 901) if ok_data else {"pass": False, "contra": False}
    v = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
    out = {"id": "MEC-CRYEQ-STRESS-L", "last_row": last, "data_ok": ok_data, "cell": cell, "verdict": v}
    if record:
        C.record("MEC-CRYEQ-STRESS-L", "clean_holdout", v, {**cell, "data_ok": ok_data, "last_row": last}, note="CRYEQ later read (cryeq.later.read_stress_l)")
    return out


def read_wk_l(now_ms: int | None = None, record: bool = False, as_of: datetime | None = None) -> dict:
    now = _now(now_ms)
    if now < datetime.fromisoformat(C.LATER_WK_READ).replace(tzinfo=UTC):
        raise SystemExit(f"MEC-TFPERP-WKBTC-L reads on or after {C.LATER_WK_READ}")
    lo, hi = C.LATER_WK
    lb = D.lake_1h([C.BTC, C.PERP_PRIMARY], datetime(2026, 12, 25, tzinfo=UTC), as_of=as_of or now)
    P = D.wk_panel(C.PERP_PRIMARY, lb, lo, hi)
    n_wk = len(np.unique(P["week"][P["win"] == "weekend"]))
    ok_data = n_wk >= 15
    cell = S.wk_cell(P["x"], P["y"], P["win"], P["week"], C.SEED + 902) if ok_data else {"pass": False, "contra": False}
    v = "supports" if cell["pass"] else ("contradicts" if cell["contra"] else "inconclusive")
    out = {"id": "MEC-TFPERP-WKBTC-L", "weekends": n_wk, "data_ok": ok_data, "cell": cell, "verdict": v}
    if record:
        C.record("MEC-TFPERP-WKBTC-L", "clean_holdout", v, {**cell, "data_ok": ok_data, "weekends": n_wk}, note="CRYEQ later read (cryeq.later.read_wk_l)")
    return out
