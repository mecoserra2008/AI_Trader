"""BTCEQ later reads (frozen at the premise commit). Nothing is read before the stated dates.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.btceq.later corr | ushrs

corr   MEC-BTCEQ-CORR-L (on or after 2028-01-10): vol-standardised daily log returns of cotx/raw BTC_F and ES_F (common days,
       each over the sd of its previous 60 returns: data.daily_z) with ds in calendar 2027; r = Pearson correlation, n pairs.
       Fisher-z interval with the premise's calibration factor (the largest stationary-bootstrap / Fisher SE ratio over the
       2018-2026 years, floored at 1): lb90, ub90 = tanh(atanh r -/+ 1.645 x factor / sqrt(n - 3)). supports iff lb90 > the
       frozen reference (mean of the 2019-2022 yearly correlations, premise.json corr_ref); contradicts iff ub90 < the
       reference; inconclusive otherwise; data-failed when n < 150 or either file ends before 2027-12-24.
ushrs  MEC-BTCEQ-USHRS-L (on or after 2027-07-12; registered only if the premise's HO power < 0.5): the primary's statistic on
       trade dates 2027-01-04 .. 2027-06-30 with the premise's HO t lines (the closest sample size); supports iff pass,
       contradicts iff contra, inconclusive otherwise; data-failed under MIN_DAYS usable days or when the NQ_F 1h file or the
       bn1h BTCUSDT file ends before 2027-06-30.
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


def read_corr(force_date: str | None = None) -> dict:
    d = force_date or C.today().isoformat()
    if d < C.LATER_CORR_READ:
        raise SystemExit(f"MEC-BTCEQ-CORR-L refuses before {C.LATER_CORR_READ}")
    pr = C.gate()
    if not _pins_ok(pr):
        raise SystemExit("MEC-BTCEQ-CORR-L: a pinned code file changed")
    Z = D.daily_z("BTC_F", "ES_F")
    m = (Z["ds"] >= C.LATER_CORR[0]) & (Z["ds"] < C.LATER_CORR[1])
    z = Z.filter(m)
    n = z.height
    last = min(max(D.cotx_close("BTC_F")), max(D.cotx_close("ES_F")))
    if n < C.CORR_MIN_N or last < "2027-12-24":
        out = {"verdict": "data-failed", "n": n, "last": last}
    else:
        r = float(np.corrcoef(z["za"].to_numpy(), z["zb"].to_numpy())[0, 1])
        v, lb, ub = S.corr_rule(r, n, pr["corr_ref"], pr["fisher_factor"])
        out = {"verdict": v, "r": r, "n": n, "lb90": lb, "ub90": ub, "ref": pr["corr_ref"], "factor": pr["fisher_factor"], "last": last}
    C.save("later_corr.json", out)
    C.log("MEC-BTCEQ-CORR-L", out)
    return out


def read_ushrs(force_date: str | None = None) -> dict:
    d = force_date or C.today().isoformat()
    if d < C.LATER_USHRS_READ:
        raise SystemExit(f"MEC-BTCEQ-USHRS-L refuses before {C.LATER_USHRS_READ}")
    pr = C.gate()
    if not _pins_ok(pr):
        raise SystemExit("MEC-BTCEQ-USHRS-L: a pinned code file changed")
    from .run import _cell, _judge

    fs, cs = D.fut_series(C.FUT), D.crypto_series(C.BTC)
    P = D.panel(C.FUT, C.BTC, fs=fs, cs=cs, segs={"L": C.LATER_USHRS})
    Q = D.sub(P, P["seg"] == "L")
    days = len(set(Q["td"].tolist()))
    f_last = max(fs["td"].tolist()) if len(fs["td"]) else ""
    c_last = max(cs["td"].tolist()) if len(cs["td"]) else ""
    if days < C.MIN_DAYS or f_last < "2027-06-30" or c_last < "2027-06-30":
        out = {"verdict": "data-failed", "days": days, "fut_last": f_last, "btc_last": c_last}
    else:
        c = _judge(_cell(Q, Q["session"] == "cash", Q["session"] == "glob", C.SEED + 200), pr["t_lines"]["HO"])
        v = "supports" if c["pass"] else ("contradicts" if c["contra"] else "inconclusive")
        out = {"verdict": v, **c}
    C.save("later_ushrs.json", out)
    C.log("MEC-BTCEQ-USHRS-L", out)
    return out


if __name__ == "__main__":
    {"corr": read_corr, "ushrs": read_ushrs}[sys.argv[1]]()
