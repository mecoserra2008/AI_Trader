"""OSA-MACROPCA-RV-L (frozen at the premise commit; refuses before 2028-01-10, without the premise's all_pass or when a pinned
code file changed; input hashes are NOT checked, because the read needs refreshed FRED files, lake vintages and bn1h bars).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.macropc.later

The primary's expanding window continued through calendar 2027: target months 2027-01 .. 2027-12 (training = every earlier
month from 2015-01), the premise's transform choice, d = QLIKE(HAR) - QLIKE(HAR + 3 PCA factors), DM HAC t (Bartlett lag 3)
over the 2027 months against the premise's later lines (12-month blocks of IS null worlds). Supports iff >= 10 months, mean
d > 0 and t > later pass; contradicts iff t < later contra; data-failed (inconclusive, run false) under 10 months, when the
macro panel's 2027-12-01 row is incomplete or the daily BTC series ends before 2027-12-31.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime

import numpy as np

from . import common as C
from . import data as D
from . import models as M


def read() -> dict:
    if str(C.today()) < C.LATER_READ:
        raise SystemExit(f"MACROPC later read refuses before {C.LATER_READ}")
    pr = C.gate(check_inputs=False)
    L = pr["d"]["lines"]
    src = D.Sources(alfred=True)
    P = D.panel(src, end=C.LATER[1], choice=pr["b"]["choice"])
    end_ms = int(datetime(2028, 1, 1, tzinfo=UTC).timestamp() * 1000)
    daily = D.btc_daily(end_ms=end_ms)
    last_row_ok = bool(np.all(np.isfinite(P["Z"][-1])))
    if max(daily.d) < date(2027, 12, 31) or not last_row_ok:
        return {"run": False, "verdict": "inconclusive", "daily_last": str(max(daily.d)), "panel_last_row_complete": last_row_ok}
    rows = D.monthly_rows(D.daily_sq(daily), hi=C.LATER[1])
    oos, rk = M.oos_index(rows), M.row_k(rows, P["origins"])
    des = M.designs(P["Z"], rk, oos, ("pc3",))
    base = M.forecasts(rows, oos, "har")
    prim = M.forecasts(rows, oos, "ols", des)
    c = M.dm_cells(rows, oos, base, prim)
    sel = np.array([C.LATER[0] <= str(m) < C.LATER[1] for m in rows.month]) & np.isin(np.arange(len(rows)), oos)
    n = int(sel.sum())
    if n < C.MIN_N["later"]:
        return {"run": False, "verdict": "inconclusive", "n": n}
    mu, t = M.nw_t(c["_d"][sel], C.NW_LAG)
    v = "supports" if (mu > 0 and t > L["later_pass"]) else ("contradicts" if t < L["later_contra"] else "inconclusive")
    return {"run": True, "verdict": v, "n": n, "d": mu, "t": t, "lines": {"pass": L["later_pass"], "contra": L["later_contra"]}}


def main(argv: list[str]) -> int:
    C.log(read())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
