"""TFFBTC later reads (frozen at the premise commit; refuse before their read date, without the premise's all_pass or when a
pinned code file changed; the input hashes are NOT checked, because the reads need refreshed TFF / cotx / bn1h files).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tffbtc.later [basis | cotr]

MEC-TFFBTC-BASIS-L: MEC-TFFBTC-BASIS's statistic (data.weekly_pairs on the refreshed files; stats.cell with the premise's
later lines, about 40 pairs) on pairs whose later report date is in calendar 2027. Supports iff >= 15 pairs, b > 0, lb90 > 0
and t > the later pass line; contradicts iff ub90 < 0 and t < the later contra line; data-failed (inconclusive, run false) under
15 pairs, when the TFF file's last report is before 2027-12-15, or cotx BTC_F ends before 2027-12-24.
OSA-COTR-BTC-L: origins dated in 2027 whose 28-day window ends by 2027-12-31; the HO residual-slope test on the IS-fitted
baseline FROZEN in res_cotr.json (base_coef_is), with the premise's later lines (about 45 origins). Supports iff >= 20 origins,
slope > 0 and t > pass line; contradicts iff t < contra line; data-failed under 20 origins or when the daily BTC series ends
before 2027-12-31.
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np

from . import common as C
from . import data as D
from . import stats as S


def _refuse() -> dict:
    if str(C.today()) < C.LATER_READ:
        raise SystemExit(f"TFFBTC later reads refuse before {C.LATER_READ}")
    return C.gate(check_inputs=False)


def read_basis() -> dict:
    pr = _refuse()
    L = pr["lines_basis_later"]
    t = D.tff_weekly()
    bd = D.basis_daily()
    last_rep = max(t.report)
    cme_last = max(bd["date"].to_list())
    p = D.weekly_pairs(t, bd)
    w = p[(p.report.astype(str) >= C.LATER[0]) & (p.report.astype(str) < C.LATER[1])].reset_index(drop=True)
    ok = len(w) >= C.MIN_N["HO"] and last_rep >= date(2027, 12, 15) and cme_last >= date(2027, 12, 24)
    if not ok:
        return {"run": False, "verdict": "inconclusive", "n": len(w), "tff_last": str(last_rep), "cme_last": str(cme_last)}
    idx = S.cbb_index(len(w), C.BLOCK, C.N_BOOT, np.random.default_rng(C.SEED + 3000))
    c = S.cell(w.zB.to_numpy(float), w.zL.to_numpy(float), idx=idx, lines=L)
    v = "supports" if c.get("pass") else ("contradicts" if c.get("contra") else "inconclusive")
    return {"run": True, "verdict": v, "cell": c, "lines": L}


def read_cotr() -> dict:
    pr = _refuse()
    L = pr["lines_cotr_later"]
    base = np.array(C.load("res_cotr.json")["asset_mgr"]["base_coef_is"], dtype=float)
    t = D.tff_weekly()
    daily = D.btc_daily()
    if max(daily.d) < date(2027, 12, 31):
        return {"run": False, "verdict": "inconclusive", "daily_last": str(max(daily.d))}
    P = D.cotr_panel(t, daily, crowd="W", end=date(2027, 12, 31))
    H = P[(P.origin.astype(str) >= C.LATER[0]) & (P.origin.astype(str) < C.LATER[1])].reset_index(drop=True)
    if len(H) < 20:
        return {"run": False, "verdict": "inconclusive", "n": len(H)}
    v = S.cotr_vars(H)
    e = v["y"] - v["X"] @ base
    X = np.column_stack([np.ones(len(e)), v["c"]])
    b, se = S.nw_ols(X, e, C.NW_LAG)
    tt = float(b[1] / se[1])
    verdict = "supports" if (b[1] > 0 and tt > L["pass"]) else ("contradicts" if tt < L["contra"] else "inconclusive")
    return {"run": True, "verdict": verdict, "n": len(H), "slope": float(b[1]), "t": tt, "lines": L}


def main(argv: list[str]) -> int:
    k = (argv or ["basis"])[0]
    r = read_basis() if k == "basis" else read_cotr()
    C.log(k, r)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
