"""OPTREL later reads (IP-1): MEC-IEV-NFP-L and MEC-IEV-CPI-ALL-L on the 2027 releases.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrel.later [--as-of YYYY-MM-DD] [--dry-run]

Frozen rule: OPTREL's lev and stats.seg_rule (calibrated on the 2027 design, seeds stats.thr_seed + 5000 via kind offsets),
on O6F rows rebuilt by optrel.build for 2027 (data/research/optrel/days_BTC_2027.parquet, the same o6fomc.build.price_day
estimator). It needs the option history, the OPTW2 / SVIX fits and the perp hourly file extended through 2028-01-01 (a
user-approved refresh; nothing is downloaded by this module). Refuses before 2028-01-10 00:00 UTC and without the OPTREL
premise's all_pass (RB-1). Data-failed (inconclusive, run false) when the rows file is missing or holds no row on or after
2027-12-24. Supports iff the 2027 mean lev passes (>= 5 events); contradicts iff it fails; else inconclusive.
"""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime

import numpy as np

from ai_trader.research.fomcx import stats as FS

from . import common as C
from . import stats as ST

ROWS_L = C.OUT / f"days_{C.COIN}_2027.parquet"
IDS_L = {"MEC-IEV-NFP-L": "nfp", "MEC-IEV-CPI-ALL-L": "cpi"}
MIN_EV_L = 5


def read(as_of: str | None = None, dry_run: bool = False) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"OPTREL later read refuses before {C.LATER_READ}")
    C.gate()
    out: dict = {}
    if not ROWS_L.exists():
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows file missing (needs the user-approved option refresh)"} for h in IDS_L}
    rows = C.ok_rows(ROWS_L)
    if not rows or max(rows) < date(2027, 12, 24):
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows end before 2027-12-24"} for h in IDS_L}
    cal = C.calendar()
    for hid, kind in IDS_L.items():
        ev = [x | {"seg": "L"} for x in C.events(kind, rows, cal)["events"] if C.LATER[0] <= x["event"] < C.LATER[1]]
        s0 = C.SEED + 5000 + 1000 * ST.KIND_IX[kind]
        d0 = FS.pseudo_mean(ev, 0.0, C.REPS_CAL, s0)
        r = FS.mean_rule([x["lev"] for x in ev], C.N_BOOT, s0 + 7)
        if len(d0) and r["mean"] is not None:
            t = FS.thresholds(d0, FS.pseudo_mean(ev, 0.0, C.REPS_CAL, s0 + 1))
            ps, fl = FS.cal_flags(r["mean"], t, 0.0)
            p = float((1 + np.sum(d0 >= r["mean"])) / (len(d0) + 1))
        else:
            t, ps, fl, p = None, False, False, None
        v = "supports" if ps and len(ev) >= MIN_EV_L else ("contradicts" if fl and len(ev) >= MIN_EV_L else "inconclusive")
        out[hid] = {"verdict": v, "run": True, "n": len(ev), "mean": r["mean"], "thr": t, "p_cal": p}
        if not dry_run:
            C.record(hid, "clean_holdout", v, {"n": len(ev), "mean": r["mean"], "thr": t, "p_cal": p, "family": C.FAMILY},
                     note=f"OPTREL later read {hid}: {v}; 2027 {kind} days n {len(ev)}, mean lev {r['mean']}")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--as-of")
    a.add_argument("--dry-run", action="store_true")
    x = a.parse_args()
    print(read(x.as_of, x.dry_run))
