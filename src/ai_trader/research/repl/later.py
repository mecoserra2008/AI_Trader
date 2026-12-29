"""REPL later reads (charter v3 IP-1), frozen code with refuse-before guards. Each reads once; record() is separate.

- H-REP-FIX5-BN-L: Binance shortenings with tau in [2026-11-29 16:00, 2027-06-30) UTC, H-REP-FIX5-BN's test (median z < 0,
  day-cluster bootstrap B 10,000). On or after 2027-07-15 with >= 20 events; with fewer, the window extends to the data end
  and the read waits for 20 events or 2027-12-31, whichever first. Needs a refreshed data/research/relx/binance_funding.
- H-REP-TAILX-BN-L: origins 2027-01-04 .. 2027-06-28 (targets end <= 2027-07-28) on H-REP-TAILX-BN's 45 perps where alive;
  walk_nb as frozen; on or after 2027-08-02. Needs refreshed Binance 1h bars in data/research/casclong/bn1h.
- H-REP-FCAP-BN-L: 8h origins 2026-12-01 .. 2027-05-31 16:00 (targets end <= 2027-06-03 16:00); fcap2.walk as frozen
  (quarterly expanding refits continue: 2027-01-01, 2027-04-01); on or after 2027-06-15. Needs refreshed Binance funding and
  1h bars (with OI).

Nothing here downloads. Each read refuses before its date and refuses if its inputs do not reach the window end.

    .venv/Scripts/python.exe -m ai_trader.research.repl.later fix5|tailx|fcap
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.repl import common as C

READS = {
    "fix5": {"id": "H-REP-FIX5-BN-L", "on_or_after": date(2027, 7, 15), "final": date(2027, 12, 31), "w0": C.ms(2026, 11, 29, 16), "w1": C.ms(2027, 6, 30),
             "min_events": 20},
    "tailx": {"id": "H-REP-TAILX-BN-L", "on_or_after": date(2027, 8, 2), "o0": C.ms(2027, 1, 4), "o1": C.ms(2027, 6, 28)},
    "fcap": {"id": "H-REP-FCAP-BN-L", "on_or_after": date(2027, 6, 15), "o0": C.ms(2026, 12, 1), "o1": C.ms(2027, 5, 31, 16)},
}


def refuse_before(key: str, today: date | None = None) -> None:
    today = today or datetime.now(UTC).date()
    r = READS[key]
    if today < r["on_or_after"]:
        raise SystemExit(f"{r['id']} is read on or after {r['on_or_after']}; today is {today}")


def data_end_funding() -> int:
    return max(int(C.bn_funding(s)[0][-1]) for s in C.bn_symbols())


def data_end_bn1h() -> int:
    return max(int(pl.read_parquet(p, columns=["ts"])["ts"].max()) + C.H1 for p in C.BN1H.glob("*.parquet"))


def read_fix5(today: date | None = None) -> dict:
    from ai_trader.research.repl import fix5bn as F

    refuse_before("fix5", today)
    r = READS["fix5"]
    today = today or datetime.now(UTC).date()
    end = data_end_funding()
    if end < r["w1"] + 24 * C.H1:
        raise SystemExit("Binance funding does not reach 2027-07-01 00:00 UTC: refresh data/research/relx/binance_funding first (user decision)")
    w1 = r["w1"]
    E = F.events(t_lo=r["w0"], t_hi=end).filter(pl.col("event") & (pl.col("r_tau") != 0) & (pl.col("tau") < w1))
    if E.height < r["min_events"]:
        w1 = end - 24 * C.H1
        E = F.events(t_lo=r["w0"], t_hi=end).filter(pl.col("event") & (pl.col("r_tau") != 0) & (pl.col("tau") < w1))
        if E.height < r["min_events"] and today < r["final"]:
            raise SystemExit(f"only {E.height} events; the read needs {r['min_events']} (or {r['final']})")
    b = F.boot(E["z"].to_numpy(), E["day"].to_numpy())
    v = "supports" if (b["stat"] is not None and b["stat"] < 0 and b["p_lt"] < 0.05) else \
        "contradicts" if (b["p_gt"] is not None and b["p_gt"] < 0.05) else "inconclusive"
    return {"id": r["id"], "segment": "clean_holdout", "verdict": v, "boot": b, "n_events": E.height, "window_end": w1}


def read_tailx(today: date | None = None) -> dict:
    from ai_trader.research.repl import tailxbn as T
    from ai_trader.research.tailx import common as TC
    from ai_trader.research.tailx import model as TM

    refuse_before("tailx", today)
    r = READS["tailx"]
    end = data_end_bn1h()
    if end < r["o1"] + 30 * C.DAY:
        raise SystemExit("bn1h does not reach 2027-07-28: refresh Binance 1h bars first (user decision)")
    syms = C.load("tailx.json")["universe"]
    keep_end, keep = T.BN_END, (TC.IS0, TC.IS1, TC.HO0)
    T.BN_END = end
    tab, zev, zz, _ = T.build(syms)
    TC.IS1, TC.HO0 = T.IS1_BN, r["o0"]
    try:
        res = TM.walk_nb(tab.filter(pl.col("t") <= r["o1"]), zev, zz, r["o1"] + 30 * C.DAY)
    finally:
        T.BN_END = keep_end
        TC.IS0, TC.IS1, TC.HO0 = keep
    s = res["seg"]["clean_holdout"]
    v = "supports" if (s["mean_d"] > 0 and s["p_gt"] < 0.05) else "contradicts" if s["p_lt"] < 0.05 else "inconclusive"
    return {"id": r["id"], "segment": "clean_holdout", "verdict": v, "seg": s}


def read_fcap(today: date | None = None) -> dict:
    from ai_trader.research.repl import fcapbn as F

    refuse_before("fcap", today)
    r = READS["fcap"]
    if data_end_funding() < r["o1"] + 72 * C.H1 or data_end_bn1h() < r["o1"] + 72 * C.H1:
        raise SystemExit("Binance funding / 1h bars do not reach 2027-06-03 16:00: refresh first (user decision)")
    keep = (F.REFITS, F.HO)
    F.REFITS = F.REFITS + [C.ms(2027, 1, 1), C.ms(2027, 4, 1)]
    F.HO = (r["o0"], r["o1"])
    try:
        P = F.build(F.universe())
        res = F.walk(P, True)
    finally:
        F.REFITS, F.HO = keep
    s = res["clean_holdout"]
    v = "supports" if (s["dm"]["mean_d"] > 0 and s["dm"]["p_gt"] < 0.05) else "contradicts" if s["dm"]["p_lt"] < 0.05 else "inconclusive"
    return {"id": r["id"], "segment": "clean_holdout", "verdict": v, "res": s}


if __name__ == "__main__":
    k = sys.argv[1]
    f = {"fix5": read_fix5, "tailx": read_tailx, "fcap": read_fcap}[k]
    print(json.dumps(C.jsonable(f()), indent=1, default=str))
