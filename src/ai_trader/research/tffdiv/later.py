"""TFFDIV later read (frozen at the premise commit; refuses before its read date, without the premise's all_pass, when a pinned
code file or a frozen parent file changed; the input hashes are NOT checked, because the read needs refreshed TFF / cotx files).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tffdiv.later

DIR-TFF-AMLF-NQ-L: DIR-TFF-AMLF-NQ's statistic (data.panel on the refreshed files: the same signal, entry, 4-week hold, cost)
on reports whose entry is in calendar 2027-2028 (about 100 reports). Supports iff >= 15 active trades and the mean net > the
premise's later pass line; contradicts iff the mean net < the later contra line; data-failed (inconclusive, run false) under 15
active trades, when the TFF file's last report is before 2028-12-12, or the cotx NQ_F rows end before 2029-02-05.
"""

from __future__ import annotations

import sys
from datetime import date

from . import common as C
from . import data as D
from . import stats as S


def read() -> dict:
    if str(C.today()) < C.LATER_READ:
        raise SystemExit(f"TFFDIV later read refuses before {C.LATER_READ}")
    pr = C.gate(check_inputs=False)
    L = pr["lines_later"]
    t = D.tff_weekly(C.CODE_NQ)
    Dd = D.daily(C.NQF, end="2100-01-01")
    last_rep = max(t.report)
    last_day = str(Dd["ds"][-1])
    p = D.panel(t=t, Dd=Dd)
    w = p[(p.entry >= C.LATER[0]) & (p.entry < C.LATER[1])].reset_index(drop=True)
    c = S.cell(w.net.to_numpy(float), w.pos.to_numpy(float), C.H_WEEKS, L)
    ok = c["n"] >= C.MIN_N["L"] and last_rep >= date(2028, 12, 12) and last_day >= "2029-02-05"
    if not ok:
        return {"run": False, "verdict": "inconclusive", "n": c["n"], "tff_last": str(last_rep), "cotx_last": last_day}
    v = "supports" if c.get("pass") else ("contradicts" if c.get("contra") else "inconclusive")
    return {"run": True, "verdict": v, "cell": c, "lines": L}


def main(argv: list[str]) -> int:
    C.log("later", read())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
