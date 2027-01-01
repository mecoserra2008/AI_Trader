"""WKIEV later reads (IP-1): MEC-IEV-WKND-L, MEC-IEV-WKTREND-L and MEC-IEV-HOLWK-L on the 2027 Saturdays and NYSE holidays.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkiev.later [--as-of YYYY-MM-DD]

Frozen rule (at the premise commit). Rows: data/research/wkiev/days_BTC_2027.parquet (columns day, ok, w1: the D+1-expiry ATM
total implied variance at D 08:00 UTC built with O6F's estimator on OPTW2-style fits of 2027 trades from the Deribit recorder or
a user-approved history pull). Saturdays 2027-01-02 .. 2027-12-25, the Saturday matched rule (common.sat_matched with last
2027-12-31 and no IS / HO cut), NYSE holidays = USHOL's rule-based 2027 list (weekdays), holiday lev by HOLOPT's frozen rule.
  WKND-L     supports iff >= 30 usable Saturdays, mean lev_sat < 0 and < the 2027 lower line (stats.level_lines: the more
             conservative of the 4-week block bootstrap, studentized, 13-week worlds and the relabelled 2027 Tuesdays);
             contradicts iff mean > the upper line.
  WKTREND-L  d = mean lev_sat(2027) - mean lev_sat(2021-22) (the registered IS E1 cell, OPTREL's rows); supports iff d < 0 and
             < the lower line of the difference (families A, S, W as the HO rule); contradicts iff d > the upper line.
  HOLWK-L    Delta = mean lev_hol(2027) - mean lev_sat(2027); supports iff >= 5 usable holidays and Delta > 0 and > the upper
             line (stats.holwk_lines: holiday cluster bootstrap, 2027 cluster-shift placebo, studentized, 13-week Saturday
             worlds); contradicts iff Delta < the lower line.
Data-failed (inconclusive, run false) when the rows file is missing, ends before 2027-12-24, or the release calendar has no 2027
CPI row. Refuses before 2028-01-10 00:00 UTC, without the premise's all_pass (RB-1), or when a pinned file changed. Nothing is
downloaded here.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C
from . import stats as S

ROWS_L = C.OUT / "days_BTC_2027.parquet"
LAST_L = date(2027, 12, 31)
MIN_SAT_L = 30
MIN_HOL_L = 5
IDS_L = ("MEC-IEV-WKND-L", "MEC-IEV-WKTREND-L", "MEC-IEV-HOLWK-L")
PINS = ("src/ai_trader/research/wkiev/later.py", "src/ai_trader/research/wkiev/stats.py", "src/ai_trader/research/wkiev/common.py",
        "src/ai_trader/research/holopt/stats.py", "src/ai_trader/research/ushol/data.py")


def _sha(rel: str) -> str:
    return hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pins_now() -> dict:
    return {k: _sha(k) for k in PINS}


def holidays_2027() -> list[date]:
    from ai_trader.research.ushol import data as UD

    return sorted(d for d in UD.hand_holidays(2027, 2027) if d.weekday() < 5)


def read_all(w1: dict, w1_is: dict, hol_all: set, cal: dict, seed: int) -> dict:
    from ai_trader.research.holopt import stats as HS

    rng = np.random.default_rng(seed)
    near = C.near_rel(cal)
    rel = C.rel_days(cal)
    a, b = date(2027, 1, 1), LAST_L
    sat = S.lev(S.anchors("sat", start=a, end=b), w1, hol_all, near, last=LAST_L, split=False, seg="L")
    tue = S.lev(S.anchors("tue", start=a, end=b, hol=hol_all, excl=rel), w1, hol_all, near, last=LAST_L, split=False, seg="L")
    out: dict = {}
    if len(sat) < MIN_SAT_L:
        return {h: {"verdict": "inconclusive", "run": True, "n_sat": len(sat), "why": f"{len(sat)} usable Saturdays (< {MIN_SAT_L})"} for h in IDS_L}
    x = np.array([e["x"] for e in sat])
    lt = np.array([e["x"] for e in tue]) if len(tue) >= C.MIN_CELL else None
    ll = S.level_lines(x, rng, tue=lt)
    m = float(x.mean())
    out["MEC-IEV-WKND-L"] = {"verdict": "supports" if (m < 0 and m < ll["lo"]) else "contradicts" if m > ll["hi"] else "inconclusive",
                             "run": True, "n_sat": len(sat), "mean": m, "lo": ll["lo"], "hi": ll["hi"], "families": ll["families"]}
    # WKTREND-L: 2027 minus the registered IS 2021-22 cell (the IS rows and the IS matched rule)
    e1 = [e for e in S.lev(S.anchors("sat"), w1_is, set(C.holidays()), near) if e["seg"] == "E1"]
    xe = np.array([e["x"] for e in e1])
    le = S.level_lines(xe, rng)
    dA = ll["_draws"]["A"] - le["_draws"]["A"]
    dW = ll["_draws"]["W"] - le["_draws"]["W"]
    se = float(np.sqrt(ll["se_block"] ** 2 + le["se_block"] ** 2))
    fam = {"A": (float(np.quantile(dA, 0.05)), float(np.quantile(dA, 0.95))), "W": (float(np.quantile(dW, 0.05)), float(np.quantile(dW, 0.95))),
           "S": (-ll["t_q95"] * se, ll["t_q95"] * se)}
    lo, hi = min(v[0] for v in fam.values()), max(v[1] for v in fam.values())
    d = m - float(xe.mean())
    out["MEC-IEV-WKTREND-L"] = {"verdict": "supports" if (d < 0 and d < lo) else "contradicts" if d > hi else "inconclusive",
                                "run": True, "diff": d, "lo": lo, "hi": hi, "families": fam, "n_e1": len(e1)}
    # HOLWK-L
    hd = holidays_2027()
    ev = HS.diffs(hd, w1, hol_all, cal)
    if len(ev) < MIN_HOL_L:
        out["MEC-IEV-HOLWK-L"] = {"verdict": "inconclusive", "run": True, "n_hol": len(ev), "why": f"{len(ev)} usable holidays (< {MIN_HOL_L})"}
        return out
    xmap = {}
    dd = date(2027, 1, 1)
    while dd <= LAST_L:
        if dd.weekday() < 5 and dd not in hol_all and dd not in rel:
            e = HS.diffs([dd], w1, hol_all, cal)
            if e:
                xmap[dd] = e[0]["x"]
        dd += timedelta(days=1)
    days = [e["date"] for e in ev]
    hx = np.array([e["x"] for e in ev])
    pw = HS.placebo_worlds(days, xmap, C.N_BOOT, (seed, 4))
    hl = S.holwk_lines({"L": S.cluster_boot(days, hx, C.N_BOOT, rng)}, {"L": pw["pooled"] - pw["pooled"].mean()},
                       {"L": ll["_draws"]["A"]}, {"L": ll["_draws"]["W"]}, {"L": len(ev)}, len(HS.clusters(days)))
    delta = float(hx.mean() - m)
    out["MEC-IEV-HOLWK-L"] = {"verdict": "supports" if (delta > 0 and delta > hl["hi"]) else "contradicts" if delta < hl["lo"] else "inconclusive",
                              "run": True, "n_hol": len(ev), "delta": delta, "lo": hl["lo"], "hi": hl["hi"], "families": hl["families"]}
    return out


def read(as_of: str | None = None) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"WKIEV later read refuses before {C.LATER_READ}")
    C.gate()
    frozen = C.load("pins_later.json")
    if pins_now() != frozen:
        raise SystemExit(f"WKIEV later read: code pins changed {pins_now()} vs {frozen}")
    if not ROWS_L.exists():
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows file missing (needs 2027 BTC option fits: user decision)"} for h in IDS_L}
    w1 = C.rows(ROWS_L, "w1", last=LAST_L)
    cal = C.calendar()
    if not w1 or max(w1) < date(2027, 12, 24) or not any(d.year == 2027 for d in cal["cpi"]):
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows end before 2027-12-24 or no 2027 calendar"} for h in IDS_L}
    from ai_trader.research.ushol import data as UD

    hol_all = set(UD.hand_holidays(2015, 2028)) | set(C.holidays())
    out = read_all(w1, C.rows(C.ROWS_BTC, "w1"), hol_all, cal, C.SEED + 2027)
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    print(read(ap.parse_args().as_of))
