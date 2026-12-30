"""VOVREP IP-1 later reads (frozen at the premise commit; registered with the block).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name vovrep_l -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.vovrep.later allperp

REP-VOV-ALLPERP-L: REP-VOV-ALLPERP's frozen statistic on the allperp crypto daily panel as refreshed at the read
(crytrait.data.daily_panel: types '' and innovation, closed perps included, 7-day listing burn-in, bars closing by 2027-07-01),
minus the pegged tokens; predictor window [2025-07-01, 2027-01-01), forward window [2027-01-01, 2027-07-01); units with >= 90
scored days in each window. Refuses before 2027-07-08 and unless allperp reaches the bar opening 2027-06-30.

REP-VOV-BN has no later read: its holdout power is above 0.5 (premise), so IP-1 does not apply.
"""

from __future__ import annotations

import sys

import polars as pl

from ai_trader.research.vovrep import common as C
from ai_trader.research.vovrep import data as D


def _now_ms() -> int:
    from ai_trader.core.time import now

    return int(now().timestamp() * 1000)


def allperp() -> dict:
    C.gate()
    if _now_ms() < C.L_READ:
        raise SystemExit("REP-VOV-ALLPERP-L: read on or after 2027-07-08")
    from ai_trader.research.crytrait import data as CD

    lo, mid, hi = C.L_WINDOWS
    P = CD.daily_panel(end_ms=hi).filter(~pl.col("sym").is_in(sorted(C.PEGGED)))
    if int(P["t"].max()) < hi - C.DAY:
        raise SystemExit("REP-VOV-ALLPERP-L: allperp does not reach the bar opening 2027-06-30 (refresh needed)")
    parts = [D.house_daily_coin(s, P.filter(pl.col("sym") == s))[0] for (s,) in P.select("sym").unique().sort("sym").iter_rows()]
    H = pl.concat(parts)
    j = D.allperp_units(H, "L", halves={"L": ((lo, mid), (mid, hi))}, floors=(C.L_FLOOR, C.L_FLOOR))
    t = C.trait_test(j["b"].to_numpy(), D.controls(j), j["b_2"].to_numpy(), D.controls(j, sfx="_2"), seed=C.SEED + 5000) if j.height >= 10 else {"rho": None}
    r = C.rule(t)
    out = {"units": j.height, "test": t, "verdict": "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")}
    C.save("later_allperp.json", out)
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["allperp"]):
        globals()[step]()
        C.log(step, "done")
