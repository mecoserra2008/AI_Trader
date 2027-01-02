"""VIXTIE later reads (frozen at the premise commit). Nothing is read before the stated dates.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vixtie.later alt | btc1h

alt    MEC-VIXTIE-ALT-L (on or after 2028-01-10): the primary's statistic (daily_alt with the 16:00 ET clock and the NQ roll
       QA, the registered VIX state, raw log-return slopes of ETH on NQ_F in 'hi' vs 'lo' days, HC1) on trade dates in calendar
       2027 with the premise's one-year-window lines (premise.json lines_alt['L']): supports iff >= 20 days per state and t >
       pass; contradicts iff t < contra; inconclusive otherwise; data-failed when cotx NQ_F or bn1h ETHUSDT ends before
       2027-12-24.
btc1h  MEC-VIXTIE-BTC1H-L (on or after 2027-07-12): the primary's pooled cash + Globex raw 1h contrast on trade dates
       2027-01-04 .. 2027-06-30 with the premise's HO lines (>= 100 hours per state and session); data-failed when the NQ_F 1h
       or bn1h BTCUSDT file ends before 2027-06-30.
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


def read_alt(force_date: str | None = None) -> dict:
    d = force_date or C.today().isoformat()
    if d < C.LATER_ALT_READ:
        raise SystemExit(f"MEC-VIXTIE-ALT-L refuses before {C.LATER_ALT_READ}")
    pr = C.gate()
    if not _pins_ok(pr):
        raise SystemExit("MEC-VIXTIE-ALT-L: a pinned code file changed")
    from ai_trader.research.btceq import data as BD

    P = D.daily_alt(C.NQF, end=C.LATER_ALT[1])
    last = min(max(BD.cotx_close(C.NQF)), max(P["ds"]))
    if last < "2027-12-24":
        out = {"verdict": "data-failed", "last": last}
    else:
        st = D.daily_state(P["ds"])
        V = D.raw_view(P, "ETH")
        m = D.seg_mask(P, *C.LATER_ALT, key="ETH")
        c = S.one(S.split(V["rb"], V["ra"], st, m))
        out = {"verdict": S.one_verdict(c["t"], pr["lines_alt"]["L"], c["n_hi"], c["n_lo"], C.MIN_STATE["L"]), **c, "lines": pr["lines_alt"]["L"], "last": last}
    C.save("later_alt.json", out)
    C.log("MEC-VIXTIE-ALT-L", out)
    return out


def read_btc1h(force_date: str | None = None) -> dict:
    d = force_date or C.today().isoformat()
    if d < C.LATER_1H_READ:
        raise SystemExit(f"MEC-VIXTIE-BTC1H-L refuses before {C.LATER_1H_READ}")
    pr = C.gate()
    if not _pins_ok(pr):
        raise SystemExit("MEC-VIXTIE-BTC1H-L: a pinned code file changed")
    from ai_trader.research.btceq import data as BD

    fs, cs = BD.fut_series(C.NQF), BD.crypto_series(C.BTC)
    f_last, c_last = max(fs["td"].tolist()), max(cs["td"].tolist())
    if f_last < "2027-06-30" or c_last < "2027-06-30":
        out = {"verdict": "data-failed", "fut_last": f_last, "btc_last": c_last}
    else:
        P = D.add_raw_1h(D.panel1h(fs, cs, segs={"L": C.LATER_1H}), fs, cs)
        st = D.hourly_state(P["td"])
        c = S.h1_stat(P["xr"], P["yr"], st, P["session"], {"L": P["seg"] == "L"})["L"]
        nmin = float(min(min(np.ravel(c[s]["n_hi"])[0], np.ravel(c[s]["n_lo"])[0]) for s in C.SESSIONS))
        t = float(np.ravel(c["POOL"]["t"])[0])
        out = {"verdict": S.one_verdict(t, pr["lines_1h"]["HO"], nmin, nmin, C.MIN_STATE_1H["L"]), "t": t,
               "diff": float(np.ravel(c["POOL"]["diff"])[0]), "n_min": nmin, "lines": pr["lines_1h"]["HO"]}
    C.save("later_btc1h.json", out)
    C.log("MEC-VIXTIE-BTC1H-L", out)
    return out


if __name__ == "__main__":
    {"alt": read_alt, "btc1h": read_btc1h}[sys.argv[1]]()
