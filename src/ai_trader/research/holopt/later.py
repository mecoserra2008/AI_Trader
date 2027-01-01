"""HOLOPT later reads (IP-1): MEC-IEV-USHOL-L and MEC-HOLVRP-BTC-L on the 2027 NYSE holidays from 2027-01-18.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holopt.later [--as-of YYYY-MM-DD]

Frozen rule (at the premise commit): the holidays are USHOL's rule-based list (ushol.data.hand_holidays(2027, 2027)) on or
after 2027-01-18 (9: MLK 01-18, Presidents 02-15, Good Friday 03-26, Memorial 05-31, Juneteenth 06-18, Independence 07-05,
Labor 09-06, Thanksgiving 11-25, Christmas 12-24); lev (or g) per holiday against USHOL's 'frozen' matched days; the null is
2027 ordinary weekdays keyed by weekday and month (stats.null_draws) and the cluster-shift placebo worlds (stats.placebo_worlds);
the lines are the more conservative of the two (q05 for the pass, q95 for the contradiction). Supports iff >= 5 holidays, mean
< 0 and < the pass line; contradicts iff >= 5 holidays and mean > the contradiction line; inconclusive otherwise. Data-failed
(inconclusive, run false) when data/research/holopt/days_BTC_2027.parquet (columns day, ok, w1: w1 = the D+1-expiry ATM total
implied variance at D 08:00 UTC built with O6F's estimator on OPTW2-style fits of 2027 trades from the Deribit recorder or a
user-approved history pull) is missing, ends before 2027-12-24, or the release calendar has no 2027 CPI row. Refuses before
2028-01-10 00:00 UTC, without the premise's all_pass (RB-1), or when a pinned file changed. Nothing is downloaded here.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C
from . import stats as S

ROWS_L = C.OUT / "days_BTC_2027.parquet"
MIN_EV_L = 5
FIRST_L = date(2027, 1, 18)
IDS_L = ("MEC-IEV-USHOL-L", "MEC-HOLVRP-BTC-L")
PINS = ("src/ai_trader/research/holopt/later.py", "src/ai_trader/research/holopt/stats.py",
        "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/ushol/data.py")


def _sha(rel: str) -> str:
    return hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pins_now() -> dict:
    return {k: _sha(k) for k in PINS}


def holidays_2027() -> list[date]:
    from ai_trader.research.ushol import data as UD

    return sorted(d for d in UD.hand_holidays(2027, 2027) if d >= FIRST_L and d.weekday() < 5)


def read_one(val: dict, hol_all: set, cal: dict, seed) -> dict:
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    xmap = {}
    d = date(2027, 1, 1)
    while d < C.LATER[1]:
        if d.weekday() < 5 and d not in hol_all and d not in rel:
            e = S.diffs([d], val, hol_all, cal)
            if e:
                xmap[d] = e[0]["x"]
        d += timedelta(days=1)
    ev = S.diffs(holidays_2027(), val, hol_all, cal)
    if len(ev) < MIN_EV_L:
        return {"verdict": "inconclusive", "run": True, "n": len(ev), "why": f"{len(ev)} usable holidays (< {MIN_EV_L})"}
    pool = S.null_pool(xmap)
    keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
    nd = S.null_draws(keys, pool, C.N_NULL, (seed, 1))
    pw = S.placebo_worlds([e["date"] for e in ev], xmap, C.N_PLACEBO, (seed, 4))
    q05 = min(float(np.quantile(nd, 0.05)), float(np.quantile(pw["pooled"], 0.05)))
    q95 = max(float(np.quantile(nd, 0.95)), float(np.quantile(pw["pooled"], 0.95)))
    m = float(np.mean([e["x"] for e in ev]))
    v = "supports" if (m < 0 and m < q05) else "contradicts" if m > q95 else "inconclusive"
    return {"verdict": v, "run": True, "n": len(ev), "mean": m, "q05": q05, "q95": q95, "p_low_iid": S.p_low(nd, m),
            "p_low_placebo": S.p_low(pw["pooled"], m), "per_day": [(str(e["date"]), round(e["x"], 5)) for e in ev]}


def read(as_of: str | None = None) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"HOLOPT later read refuses before {C.LATER_READ}")
    C.gate()
    frozen = C.load("pins_later.json")
    if pins_now() != frozen:
        raise SystemExit(f"HOLOPT later read: code pins changed {pins_now()} vs {frozen}")
    if not ROWS_L.exists():
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows file missing (needs 2027 BTC option fits: user decision)"} for h in IDS_L}
    w1 = C.rows(ROWS_L, "w1", last=date(2027, 12, 31))
    cal = C.calendar()
    if not w1 or max(w1) < date(2027, 12, 24) or not any(d.year == 2027 for d in cal["cpi"]):
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows end before 2027-12-24 or no 2027 calendar"} for h in IDS_L}
    from ai_trader.research.ushol import data as UD

    hol_all = set(UD.hand_holidays(2026, 2028))
    rv = C.rv08("BTCUSDT")
    out = {"MEC-IEV-USHOL-L": read_one(w1, hol_all, cal, C.SEED + 20271),
           "MEC-HOLVRP-BTC-L": read_one({d: rv[d] / w1[d] for d in w1 if d in rv}, hol_all, cal, C.SEED + 20272)}
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    print(read(ap.parse_args().as_of))
