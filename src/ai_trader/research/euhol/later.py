"""EUHOL later reads (IP-1): MEC-EUHOL-CRY-L and MEC-IEV-EUHOL-L on the 2027 European bank holidays with a NYSE session.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.euhol.later [--as-of YYYY-MM-DD]

Frozen rule (at the premise commit). Days: the registered union calendar (common.eu_calendar: TARGET2 / England-and-Wales /
German nationwide) for 2027 on weekdays that are not NYSE holidays by USHOL's rule-based list (ushol.data.hand_holidays(2027,
2027)): 03-29, 05-03, 05-06, 05-17, 08-30, 12-27, 12-28 (7). x per day against USHOL's 'frozen' matched days with NYSE holidays
and European days excluded (holopt.stats.diffs, >= 2 matched). Null: 2027 ordinary weekdays, the three families of the premise
(D weekday x month, U weekday, P cluster-shift placebo); lines = the most conservative (min q05, max q95). Supports iff >= 5
usable days, mean < 0 and < the pass line; contradicts iff >= 5 usable days and mean > the contradiction line; inconclusive
otherwise.
  MEC-EUHOL-CRY-L: v = RV24 of the lake's Bybit BTCUSDT LAST 1h bars (holmm.later.daily_rv: complete 24-bar UTC days, read
    as of the read time). Data-failed (run false) without a BTCUSDT 1h bar opening on or after 2028-01-03 or a 2027 CPI row.
  MEC-IEV-EUHOL-L: v = w1 of 2027 BTC option rows (columns day, ok, w1; the first existing of data/research/holopt/
    days_BTC_2027.parquet, data/research/wkiev/days_BTC_2027.parquet, data/research/euhol/days_BTC_2027.parquet, built from the
    Deribit recorder or a user-approved pull with O6F's estimator). Data-failed (run false) when missing, ending before
    2027-12-29, or without a 2027 CPI row.
Refuses before 2028-01-10 00:00 UTC, without the premise's all_pass (RB-1), or when a pinned file changed. Nothing is
downloaded here.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C
from . import stats as S

MIN_EV_L = 5
IDS_L = ("MEC-EUHOL-CRY-L", "MEC-IEV-EUHOL-L")
ROWS_L = ("data/research/holopt/days_BTC_2027.parquet", "data/research/wkiev/days_BTC_2027.parquet",
          "data/research/euhol/days_BTC_2027.parquet")
PINS = ("src/ai_trader/research/euhol/later.py", "src/ai_trader/research/euhol/stats.py", "src/ai_trader/research/euhol/common.py",
        "src/ai_trader/research/holopt/stats.py", "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/ushol/data.py",
        "src/ai_trader/research/holmm/later.py")


def _sha(rel: str) -> str:
    return hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pins_now() -> dict:
    return {k: _sha(k) for k in PINS}


def nyse_hand(y0: int, y1: int) -> set:
    from ai_trader.research.ushol import data as UD

    return set(UD.hand_holidays(y0, y1))


def eu_days(y0: int, y1: int) -> list[date]:
    ny = nyse_hand(y0, y1)
    return sorted(d for d in C.eu_calendar(y0, y1) if d.weekday() < 5 and d not in ny)


def days_2027() -> list[date]:
    return [d for d in eu_days(2027, 2027) if d.year == 2027]


def read_one(val: dict, cal: dict, seed) -> dict:
    hol = nyse_hand(2026, 2028) | set(eu_days(2026, 2028))
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    xmap = {}
    d = C.LATER[0]
    while d < C.LATER[1]:
        if d.weekday() < 5 and d not in hol and d not in rel:
            e = S.diffs([d], val, hol, cal)
            if e:
                xmap[d] = e[0]["x"]
        d += timedelta(days=1)
    ev = S.diffs(days_2027(), val, hol, cal)
    if len(ev) < MIN_EV_L:
        return {"verdict": "inconclusive", "run": True, "n": len(ev), "why": f"{len(ev)} usable days (< {MIN_EV_L})"}
    days = [e["date"] for e in ev]
    keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
    segs = sorted({k[0] for k in keys}, key=repr)
    fam, _ = S.family_lines(days, keys, segs, xmap, seed)
    q05 = min(f["thr"]["pass_q05"] for f in fam.values())
    q95 = max(f["thr"]["contra_q95"] for f in fam.values())
    m = float(np.mean([e["x"] for e in ev]))
    v = "supports" if (m < 0 and m < q05) else "contradicts" if m > q95 else "inconclusive"
    return {"verdict": v, "run": True, "n": len(ev), "mean": m, "q05": q05, "q95": q95, "families": fam,
            "per_day": [(str(e["date"]), round(e["x"], 5)) for e in ev]}


def read(as_of: str | None = None) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"EUHOL later read refuses before {C.LATER_READ}")
    C.gate()
    frozen = C.load("pins_later.json")
    if pins_now() != frozen:
        raise SystemExit(f"EUHOL later read: code pins changed {pins_now()} vs {frozen}")
    cal = C.release_calendar()
    has_cal = any(d.year == 2027 for d in cal["cpi"])
    out: dict = {}
    # CRY-L
    from ai_trader.research.holmm import later as HL

    t = datetime.now(UTC)
    rv, rets = HL.daily_rv("BTCUSDT", t, datetime(2026, 10, 1, tzinfo=UTC), datetime(2028, 1, 8, tzinfo=UTC))
    last = max(rets) if rets else 0
    if not has_cal or last < int(datetime(2028, 1, 3, tzinfo=UTC).timestamp() * 1000):
        out["MEC-EUHOL-CRY-L"] = {"verdict": "inconclusive", "run": False, "why": "no lake bar on or after 2028-01-03 or no 2027 calendar"}
    else:
        out["MEC-EUHOL-CRY-L"] = read_one(rv, cal, C.SEED + 20271)
    # IEV-L
    path = next((C.ROOT / p for p in ROWS_L if (C.ROOT / p).exists()), None)
    if path is None:
        out["MEC-IEV-EUHOL-L"] = {"verdict": "inconclusive", "run": False, "why": "rows file missing (needs 2027 BTC option fits: user decision)"}
    else:
        w1 = C.rows(path, "w1", last=date(2027, 12, 31))
        if not w1 or max(w1) < date(2027, 12, 29) or not has_cal:
            out["MEC-IEV-EUHOL-L"] = {"verdict": "inconclusive", "run": False, "why": "rows end before 2027-12-29 or no 2027 calendar"}
        else:
            out["MEC-IEV-EUHOL-L"] = read_one(w1, cal, C.SEED + 20272)
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    print(read(ap.parse_args().as_of))
