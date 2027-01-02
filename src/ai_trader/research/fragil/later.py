"""FRAGIL IP-1 later reads (frozen at the premise commit; registered before any 2027 row of the window is complete; read once on
or after 2028-01-10): OSA-FUNDBR-TAIL-L and OSA-ABSORB-TAIL-L on calendar 2027.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fragil.later [record]

Data: the whole panel is rebuilt by data.build('lake') as of 2028-01-03 00:00 UTC: the basket and AR from the lake's Bybit 1h
'last' bars (the venue the desk trades; bn1h ends 2026-12-28 and no job refreshes it), B_f from the lake's Bybit funding (as in
the primary), cross-asset AR from cotx daily_r as on disk (an arm only); grid end 2027-12-31 00:00 UTC. The walk is the registered
one (training from 2021-04-01, purged monthly origins); rows t in [2027-01-01, 2027-12-29) with t + 72 h <= 2027-12-31 00:00 UTC.
d = QLIKE(HAR) - QLIKE(HAR + X); DM HAC t (lag 24) against the premise's later lines (1-year blocks of the IS no-signal and
equal-accuracy worlds). Supports iff >= 600 rows, mean d > 0 and t > later pass; contradicts iff t < later contra; inconclusive
otherwise. DATA-FAILED (inconclusive, run false): fewer than 600 rows, or fewer than 8 basket constituents on 2027-12-30, or
fewer than 8 funding coins on any 2027 row. Refuses before 2028-01-10.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import data as D
from . import models as M

AS_OF = datetime(2028, 1, 3, tzinfo=UTC)
END = C.ms(2027, 12, 31)


def read(record: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now.date().isoformat() < C.LATER_READ:
        raise SystemExit(f"FRAGIL later reads refuse before {C.LATER_READ}")
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("FRAGIL: premise did not pass (RB-1)")
    bad = [k for k, v in pr["pins"].items() if C.pins().get(k) != v]
    if bad:
        raise SystemExit(f"FRAGIL: pinned code changed since the premise: {bad}")
    built = D.build("lake", as_of=AS_OF, end_ms=END, fund_bn_arm=False)
    F = D.to_frame(built["panel"])
    mask = D.rows_mask(F)
    tt, y, rv, Xh = M.design(F, mask)
    win = (tt >= C.LATER[0]) & (tt < C.LATER[1]) & (tt + C.HORIZON_H * C.H1 <= END)
    out = {"rows": int(win.sum())}
    nb_end = float(F["nbasket"].to_numpy()[-1])
    nf = F["nfund"].to_numpy()[(F["t"].to_numpy() >= C.LATER[0])]
    failed = win.sum() < C.MIN_N["later"] or nb_end < 8 or (len(nf) and np.nanmin(nf) < C.MIN_FUND_COINS)
    for hid, xcol in C.XCOL.items():
        L = pr["cd"][hid]["later_lines"]
        x = F[xcol].to_numpy().astype(float)[mask]
        w = M.walk(tt, y, Xh, x[:, None], end=END)
        Dm = M.loss_diff(rv, w)[:, 0]
        m = win & np.isfinite(Dm)
        mu, t = M.nw_t_mat(Dm[m][:, None])
        mu, t = float(mu[0]), float(t[0])
        if failed:
            v = "inconclusive"
        elif mu > 0 and t > L["pass"]:
            v = "supports"
        elif t < L["contra"]:
            v = "contradicts"
        else:
            v = "inconclusive"
        out[f"{hid}-L"] = {"n": int(m.sum()), "d": mu, "t": t, "lines": {"pass": L["pass"], "contra": L["contra"]}, "verdict": v,
                           "data_failed": bool(failed)}
        if record:
            C.record(f"{hid}-L", "clean_holdout", v, out[f"{hid}-L"] | {"run": not failed},
                     note=f"FRAGIL later read of {hid} (calendar 2027, lake Bybit bars and funding)")
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    read(record="record" in sys.argv[1:])
