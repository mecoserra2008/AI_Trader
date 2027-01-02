"""WKDGAP later reads (IP-1): MEC-IEV-SUNGAP-L, MEC-IEV-FRIGAP-L and MEC-IEV-WKLEARN-L on 2027.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkdgap.later [--as-of YYYY-MM-DD]

Frozen rule (at the premise commit). Rows: WKIEV's later-read file data/research/wkiev/days_BTC_2027.parquet (columns day, ok,
w1; built read-only from 2027 fits, a user decision) merged after OPTREL's rows, and bn1h RV_08 (holopt.common.rv08) through
2028-01-01 08:00 UTC. Matched rule: wkiev.common.sat_matched with last 2027-12-31 and no IS / HO cut inside 2027.
  SUNGAP-L   g on the Sundays 2027-01-03 .. 2027-12-26 (stats.gap_rows rule); supports iff >= 30 usable, mean < 0 and < the
             most conservative lower line (4-week block bootstrap, studentized, 13-week worlds, relabelled 2027 Tuesdays);
             contradicts iff mean > the upper line.
  FRIGAP-L   the same on the 2027 Fridays, CPI / NFP / FOMC Fridays excluded.
  WKLEARN-L  weekly 2027 Saturdays with y and xb (trailing 13 weeks, may reach into 2026) and xf (inside 2027); >= 20 rows;
             D = b_back - b_fwd; lines = stats.learn_null (F1, F2, F3) on the 2026-01 .. 2027-12 weekly series; supports iff
             D > the upper line and b_back > 0; contradicts iff D < the lower line.
Data-failed (inconclusive, run false) when the rows file is missing, ends before 2027-12-24, RV_08 ends before 2027-12-24 or the
release calendar has no 2027 CPI row. Refuses before 2028-01-10 00:00 UTC, without the premise's all_pass (RB-1), or when a
pinned file changed. Nothing is downloaded here.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime

import numpy as np

from ai_trader.research.wkiev import common as WC
from ai_trader.research.wkiev import stats as WS

from . import common as C
from . import stats as S

ROWS_L = C.ROOT / "data" / "research" / "wkiev" / "days_BTC_2027.parquet"
LAST_L = date(2027, 12, 31)
MIN_L = 30
MIN_WEEKS_L = 20
IDS_L = ("MEC-IEV-SUNGAP-L", "MEC-IEV-FRIGAP-L", "MEC-IEV-WKLEARN-L")
PINS = ("src/ai_trader/research/wkdgap/later.py", "src/ai_trader/research/wkdgap/stats.py", "src/ai_trader/research/wkdgap/common.py",
        "src/ai_trader/research/wkiev/stats.py", "src/ai_trader/research/wkiev/common.py")


def _sha(rel: str) -> str:
    return hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pins_now() -> dict:
    return {k: _sha(k) for k in PINS}


def read_all(b: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    a0, a1 = date(2027, 1, 1), LAST_L
    out: dict = {}
    tue = WS.lev(S.anchors("tue", b, a0, a1), b["ratio"], b["hol"], b["near"], last=LAST_L, split=False, seg="L")
    tx = np.array([e["x"] for e in tue]) if len(tue) >= C.MIN_CELL else None
    for hid, kind in (("MEC-IEV-SUNGAP-L", "sun"), ("MEC-IEV-FRIGAP-L", "fri")):
        ev = WS.lev(S.anchors(kind, b, a0, a1), b["ratio"], b["hol"], b["near"], last=LAST_L, split=False, seg="L")
        if len(ev) < MIN_L:
            out[hid] = {"verdict": "inconclusive", "run": True, "n": len(ev), "why": f"{len(ev)} usable (< {MIN_L})"}
            continue
        x = np.array([e["x"] for e in ev])
        ll = S.cell_lines(x, rng, tx)
        m = float(x.mean())
        out[hid] = {"verdict": "supports" if (m < 0 and m < ll["lo"]) else "contradicts" if m > ll["hi"] else "inconclusive",
                    "run": True, "n": len(ev), "mean": m, "lo": ll["lo"], "hi": ll["hi"], "families": ll["families"]}
    sats = WS.saturdays(date(2026, 1, 3), LAST_L)
    ey = {e["date"]: e["x"] for e in WS.lev([(s, s) for s in sats], b["w1"], b["hol"], b["near"], last=LAST_L, split=False)}
    er = {e["date"]: e["x"] for e in WS.lev([(s, s) for s in sats], b["rv"], b["hol"], b["near"], last=LAST_L, split=False)}
    y = np.array([ey.get(s, np.nan) for s in sats])
    r = np.array([er.get(s, np.nan) for s in sats])
    ho = np.zeros(len(sats), bool)                          # one side: xf may run to 2027-12-31
    rows = np.array([s >= a0 for s in sats])
    st = S.learn_stat(y, r, ho, rows)
    if st["n"] < MIN_WEEKS_L:
        out["MEC-IEV-WKLEARN-L"] = {"verdict": "inconclusive", "run": True, "n": st["n"], "why": f"{st['n']} rows (< {MIN_WEEKS_L})"}
        return out
    ln = S.learn_null(y, r, ho, rows, C.N_SURR, rng)
    rr = S.learn_rule(st, ln)
    out["MEC-IEV-WKLEARN-L"] = {"verdict": rr["verdict"], "run": True, "stat": st, "lo": ln["lo"], "hi": ln["hi"], "families": ln["families"]}
    return out


def read(as_of: str | None = None) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"WKDGAP later read refuses before {C.LATER_READ}")
    C.gate()
    frozen = C.load("pins_later.json")
    if pins_now() != frozen:
        raise SystemExit(f"WKDGAP later read: code pins changed {pins_now()} vs {frozen}")
    if not ROWS_L.exists():
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows file missing (needs 2027 BTC option fits: user decision)"} for h in IDS_L}
    w1 = WC.rows(C.ROWS_BTC, "w1") | WC.rows(ROWS_L, "w1", last=LAST_L)
    rv = WC.rv08("BTCUSDT")
    cal = WC.calendar()
    if max(w1) < date(2027, 12, 24) or max(rv) < date(2027, 12, 24) or not any(d.year == 2027 for d in cal["cpi"]):
        return {h: {"verdict": "inconclusive", "run": False, "why": "rows or RV_08 end before 2027-12-24, or no 2027 calendar"} for h in IDS_L}
    from ai_trader.research.ushol import data as UD

    hol = set(UD.hand_holidays(2015, 2028)) | set(WC.holidays())
    b = {"hol": hol, "cal": cal, "near": WC.near_rel(cal), "rel": WC.rel_days(cal), "w1": w1, "rv": rv,
         "ratio": {d: rv[d] / w1[d] for d in w1 if d in rv}}
    out = read_all(b, C.SEED + 2027)
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    print(read(ap.parse_args().as_of))
