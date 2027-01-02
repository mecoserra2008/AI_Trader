"""TFFNQ later read (frozen at the premise commit; refuses before its read date, without the premise's all_pass, when a pinned
code file or a frozen parent file changed; the input hashes are NOT checked, because the read needs refreshed TFF / cotx files).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tffnq.later

MEC-TFF-AMTIE-L: MEC-TFF-AMTIE's statistic (data.panel on the refreshed files; stats.hac_cell with the premise's later lines,
about 48 observations) on 13-week changes whose known date (release of the later report) is in calendar 2027. Supports iff
>= 30 observations, b > 0 and t > the later pass line; contradicts iff b < 0 and t < the later contra line; data-failed
(inconclusive, run false) under 30 observations, when the TFF file's last report is before 2027-12-14, or the common cotx
BTC_F / NQ_F rows end before 2027-12-24.
"""

from __future__ import annotations

import sys
from datetime import date

from . import common as C
from . import data as D
from . import stats as S


def read() -> dict:
    if str(C.today()) < C.LATER_READ:
        raise SystemExit(f"TFFNQ later read refuses before {C.LATER_READ}")
    pr = C.gate(check_inputs=False)
    L = pr["lines_later"]
    t = D.tff_weekly()
    from ai_trader.research.btcnq2 import data as BD

    Dn = BD.daily(C.BTCF, C.NQF, qa=True, end=C.LATER[1])
    last_rep = max(t.report)
    last_day = str(Dn["ds"][-1])
    p = D.changes(t, Dn["ds"], D.rolling_beta(Dn))
    w = p[(p.known.astype(str) >= C.LATER[0]) & (p.known.astype(str) < C.LATER[1])].reset_index(drop=True)
    ok = len(w) >= C.MIN_N["L"] and last_rep >= date(2027, 12, 14) and last_day >= "2027-12-24"
    if not ok:
        return {"run": False, "verdict": "inconclusive", "n": len(w), "tff_last": str(last_rep), "cotx_last": last_day}
    c = S.hac_cell(w.x.to_numpy(float), w.y.to_numpy(float), L)
    v = "supports" if c.get("pass") else ("contradicts" if c.get("contra") else "inconclusive")
    return {"run": True, "verdict": v, "cell": c, "lines": L}


def main(argv: list[str]) -> int:
    C.log("later", read())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
