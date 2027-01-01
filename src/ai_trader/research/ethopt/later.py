"""ETHOPT later reads (IP-1): MEC-IEV-ETH-CPI-L, MEC-IEV-ETH-NFP-L and MEC-IEV-ETH-FOMC-L on the 2027 events.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ethopt.later [--as-of YYYY-MM-DD] [--dry-run]

Frozen rule: ETHOPT's lev and the calibrated pseudo-event rule (stats.seg_rule's construction; seeds stats.thr_seed(kind, 'L')),
on ETH rows rebuilt for 2027 by ethopt.build's estimator (data/research/ethopt/days_ETH_2027.parquet: o6fomc.build.price_day on
optw3.common.Ctx3("ETH") + fix_ext). It needs the ETH option history (Deribit monthly pulls; Deribit keeps about 25 months), the
OPTW2 / SVIX fits and the ETH perp hourly file extended through 2028-01-01: a user-approved refresh; nothing is downloaded by
this module. Refuses before 2028-01-10 00:00 UTC, without the ETHOPT premise's all_pass (RB-1) or when a pin of PINS changed.
Data-failed (inconclusive, run false) when the rows file is missing or holds no row on or after 2027-12-24. Supports iff the
2027 mean lev passes (>= 5 events); contradicts iff it fails; else inconclusive.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime

import numpy as np

from ai_trader.research.fomcx import stats as FS

from . import common as C
from . import stats as ST

ROWS_L = C.OUT / f"days_{C.COIN}_2027.parquet"
MIN_EV_L = 5
PINS = {  # code the read depends on (sha256[:16] of the file bytes at the premise commit; checked at the read)
    "src/ai_trader/research/ethopt/stats.py": None,
    "src/ai_trader/research/ethopt/common.py": None,
    "src/ai_trader/research/optrel/common.py": None,
    "src/ai_trader/research/fomcx/stats.py": None,
    "src/ai_trader/research/o6fomc/build.py": None,
}


def _sha(rel: str) -> str:
    return hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pins_now() -> dict:
    return {k: _sha(k) for k in PINS}


def read(as_of: str | None = None, dry_run: bool = False) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"ETHOPT later read refuses before {C.LATER_READ}")
    C.gate()
    frozen = C.load("pins_later.json")
    if pins_now() != frozen:
        raise SystemExit(f"ETHOPT later read: code pins changed {pins_now()} vs {frozen}")
    if not ROWS_L.exists():
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows file missing (needs the user-approved ETH option refresh)"} for h in C.IDS_L}
    rows = C.ok_rows(ROWS_L)
    if not rows or max(rows) < date(2027, 12, 24):
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows end before 2027-12-24"} for h in C.IDS_L}
    cal = C.calendar()
    out: dict = {}
    for hid, kind in C.IDS_L.items():
        ev = [x | {"seg": "L"} for x in C.events(kind, rows, cal, lo=C.LATER[0], hi=C.LATER[1])["events"]]
        s0 = ST.thr_seed(kind, "L")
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
                     note=f"ETHOPT later read {hid}: {v}; 2027 {kind} days n {len(ev)}, mean lev {r['mean']}")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--as-of")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--freeze-pins", action="store_true")
    x = a.parse_args()
    if x.freeze_pins:
        print(C.save("pins_later.json", pins_now()))
    else:
        print(read(x.as_of, x.dry_run))
