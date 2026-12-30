"""MEC-RELDAY-ZN-L (IP-1 later read of MEC-RELDAY-ZN; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relfut.later [--dry-run]

Read on or after 2027-07-06 00:00 UTC: the 2027 H1 CPI and NFP releases (events.parquet, PIT rows with ET date in [2027-01-01,
2027-07-01): CPI 2027-01-13 .. 06-10, NFP 2027-01-08 .. 06-04 as scheduled) on ZT / ZF / ZN / ZB from data/research/cotx/raw as
refreshed by a user-approved cotx daily refresh through 2027-06-30 (data gap 2; append, never overwrite earlier rows; nothing is
downloaded here). Same statistic as MEC-RELDAY-ZN's primary: data.day_table's validity rule (the file's last row invalid), z^2 =
(r / sigma_{t-1})^2 with the span-60 EWMA, the 8 previous same-weekday event-free usable days (>= 4), RR = ratio of sums pooled over
the four contracts; the registered calibrated rule with thresholds from this segment's own design null (fomcx.stats.pseudo_ratio,
20,000 draws, seeds common.SEED + 901 / + 902): supports iff RR >= 1.0 and RR > the null's q95; contradicts iff RR < the null's q05;
inconclusive otherwise or with fewer than 6 usable releases; run false (data-failed, inconclusive) when no rates file holds a valid
row on or after 2027-06-25. Month-block bootstrap bounds (B 2,000, seed common.SEED + 900) are reported beside it.
Refuses before the read date unless dry_run (the dry run evaluates the 2026 HO segment, never a 2027 value).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from . import common as C
from . import data as DA


def tables_later(syms=C.RATES) -> dict:
    """The registered table builder on the files as they are at read time."""
    return {s: DA.table(s) for s in syms}


def read(as_of: str | None = None, dry_run: bool = False) -> dict:
    from ai_trader.research.fomcx import stats as FS

    from . import design as DE
    from . import stats as ST

    now = as_of or datetime.now(UTC).strftime("%Y-%m-%d")
    if not dry_run and now < C.LATER_READ:
        raise SystemExit(f"MEC-RELDAY-ZN-L refuses before {C.LATER_READ} (today {now})")
    seg = {"L": C.LATER_SEG} if not dry_run else {"L": C.HO}
    tabs = tables_later(C.RATES)
    last = min(max(t) for t in tabs.values() if t)
    pp = DE.pairs(C.RATES, ("cpi", "nfp"), C.REL_ERAS, tables=tabs, extra_era=seg)["pairs"]
    r = ST.ratio_rule(pp, C.N_BOOT, C.SEED + 900, with_glm=False)
    thr = FS.thresholds(FS.pseudo_ratio(pp, C.RR_H0, C.REPS_CAL, C.SEED + 901), FS.pseudo_ratio(pp, C.RR_H0, C.REPS_CAL, C.SEED + 902))
    ok_pass, ok_fail = FS.cal_flags(r["rr"], thr, C.RR_H0)
    run = dry_run or last >= C.LATER_LATEST
    if not run or r["events"] < C.LATER_MIN_EVENTS:
        v = "inconclusive"
    else:
        v = "supports" if ok_pass else ("contradicts" if ok_fail else "inconclusive")
    return {"as_of": now, "dry_run": dry_run, "last_valid_row_min_over_files": last, "run": run, "verdict": v,
            "rule": {k: x for k, x in r.items() if k != "per_event_ratio"}, "thr": thr, "pass": ok_pass, "fail": ok_fail}


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read(dry_run="--dry-run" in sys.argv)), indent=1)[:4000])
