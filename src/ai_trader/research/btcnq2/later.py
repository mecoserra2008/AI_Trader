"""BTCNQ2 later reads (frozen at the premise commit). Nothing is read before the stated dates.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.btcnq2.later tailbeta | tag

tailbeta  MEC-BTCNQ-TAILBETA-L (on or after 2028-01-10; registered because the premise's HO power is < 0.5): the primary's
          statistic (data.daily with the roll QA, stats.tb) on trade dates in calendar 2027 with the premise's one-year-window
          lines (premise.json lines['L'], from null worlds on 2025-07 .. 2026-06): supports iff >= 8 tail days and t > pass;
          contradicts iff t < contra; inconclusive otherwise; data-failed when either cotx file ends before 2027-12-24.
tag       OSA-NQVAR-TAG-L (on or after 2027-07-12; only if registered): the primary's paired recall test on trade dates
          2027-01-04 .. 2027-06-30 (>= 20 joint moves); data-failed when the NQ_F 1h or bn1h BTCUSDT file ends before 2027-06-30.
Both refuse without the premise's all_pass or when a pinned code file changed (premise.json pins).
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import common as C
from . import data as D
from . import stats as S


def _pins_ok(pr: dict) -> bool:
    for rel, h in pr["pins"]["code"].items():
        if hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] != h:
            return False
    return True


def read_tailbeta(force_date: str | None = None) -> dict:
    d = force_date or C.today().isoformat()
    if d < C.LATER_TB_READ:
        raise SystemExit(f"MEC-BTCNQ-TAILBETA-L refuses before {C.LATER_TB_READ}")
    pr = C.gate()
    if not _pins_ok(pr):
        raise SystemExit("MEC-BTCNQ-TAILBETA-L: a pinned code file changed")
    Dd = D.daily(C.BTCF, C.NQF, qa=True, end=C.LATER_TB[1])
    last = min(max(D.closes(C.BTCF)), max(D.closes(C.NQF)))
    m = D.seg_mask(Dd, *C.LATER_TB)
    if last < "2027-12-24":
        out = {"verdict": "data-failed", "last": last}
    else:
        c = S.one(S.tb(Dd["zb"][m], Dd["za"][m]))
        out = {"verdict": S.tb_verdict_one(c["t"], pr["lines"]["L"], c["n_tail"], C.MIN_TAIL["L"]), **c, "lines": pr["lines"]["L"], "last": last}
    C.save("later_tailbeta.json", out)
    C.log("MEC-BTCNQ-TAILBETA-L", out)
    return out


def read_tag(force_date: str | None = None) -> dict:
    d = force_date or C.today().isoformat()
    if d < C.LATER_TAG_READ:
        raise SystemExit(f"OSA-NQVAR-TAG-L refuses before {C.LATER_TAG_READ}")
    pr = C.gate()
    if not _pins_ok(pr):
        raise SystemExit("OSA-NQVAR-TAG-L: a pinned code file changed")
    from ai_trader.research.btceq import data as BD

    fs, cs = BD.fut_series(C.NQF), BD.crypto_series("BTCUSDT")
    P = BD.panel(C.NQF, "BTCUSDT", fs=fs, cs=cs, segs={"L": C.LATER_TAG})
    F = D.nq_forecast(fs)
    TB = D.tag_b(P, F)
    m = (P["seg"] == "L") & TB["avail"]
    f_last, c_last = max(fs["td"].tolist()), max(cs["td"].tolist())
    if f_last < "2027-06-30" or c_last < "2027-06-30":
        out = {"verdict": "data-failed", "fut_last": f_last, "btc_last": c_last}
    else:
        J = S.joint(P["x"][m], P["y"][m])
        c = S.recall_test(J, (P["session"] == "cash")[m], TB["flag"][m], P["td"][m], C.N_FLIP, C.SEED + 400)
        out = {"verdict": S.tag_verdict(c), **c}
    C.save("later_tag.json", out)
    C.log("OSA-NQVAR-TAG-L", out)
    return out


if __name__ == "__main__":
    {"tailbeta": read_tailbeta, "tag": read_tag}[sys.argv[1]]()
    _ = np
