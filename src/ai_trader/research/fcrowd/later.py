"""FCROWD IP-1 later read (frozen at the premise commit; registered before any 2027 data of the window; read once on or after the
stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcrowd.later exit

exit  OVL-FCROWD-EXIT-WS16-L: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as
      of 2027-09-07 00:00 UTC, 1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01); closed
      trades entered in [2027-01-04, 2027-06-28). The trigger uses the card's own venue: the lake's Bybit funding (Lake.read_asof
      'funding' as of 2027-09-07, venue bybit, from 2026-06-01; a print is known at max(known_ts, event_ts + 1 ms)) through
      common.pct_at (last 200 prints, event_ts > as_of - 90 d, >= 5) and common.crowded. d per trade as OVL-FCROWD-EXIT-WS16
      (funding paid included, same venue); D = mean d; t over 30-day blocks from 2027-01-04; supports iff D > 0 and t > the
      premise's HO hi, contradicts iff D < 0 and t < its lo (premise_a.json null.HO.design_t). Refuses before 2027-09-14 and
      without the premise's all_pass. Data-failed (inconclusive) with fewer than 60 closed trades, a traded symbol without Bybit
      funding, or no BTCUSDT 1h bar opening on or after 2027-09-06.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
PINS = ("ai_trader.research.fcrowd.common", "ai_trader.research.fcrowd.later", "ai_trader.research.edge20.common", "ai_trader.research.edge20.later",
        "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves", "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def bybit_funding_lake(sym: str) -> dict | None:
    from ai_trader.storage.lake import Lake

    f = Lake().read_asof("funding", AS_OF, symbols=[sym], start=datetime(2026, 6, 1, tzinfo=UTC), filters={"venue": "bybit"})
    if f.height == 0:
        return None
    f = f.unique("event_ts").sort("event_ts")
    ts = np.asarray([int(x.timestamp() * 1000) for x in f["event_ts"]], np.int64)
    kn = np.asarray([int(x.timestamp() * 1000) for x in f["known_ts"]], np.int64)
    return {"ts": ts, "known": np.maximum(kn, ts + 1), "rate": f["rate"].to_numpy().astype(float)}


def read_exit(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.edge20 import later as EL

    hid = "OVL-FCROWD-EXIT-WS16-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null"]["HO"]["design_t"]
    st, closed, _ = EL._stream_trades()
    tt = [t for t in closed if WIN[0] <= t["entry_ms"] < WIN[1]]
    fund = {s: bybit_funding_lake(s) for s in {t["symbol"] for t in tt}}
    btc_ok = st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    ok = bool(btc_ok and len(tt) >= 60 and all(v is not None for v in fund.values()))
    cell: dict = {"pass": False, "contra": False, "n": len(tt), "symbols_without_funding": sorted(s for s, v in fund.items() if v is None)}
    if ok:
        costs = TS._costs()
        d, fired = [], 0
        for t in tt:
            dd = st["data"][t["symbol"]]
            mk = C.trade_marks(t, dd, fund[t["symbol"]], costs)
            k = C.first_fire(C.crowded(C.pct_at(fund[t["symbol"]], mk["t"]), int(t["side"])))
            fired += int(k is not None)
            d.append(C.exit_r(mk, k) - C.exit_r(mk, None))
        blk = C.block_ids(np.asarray([t["entry_ms"] for t in tt], np.int64), WIN[0])
        u, inv = np.unique(blk, return_inverse=True)
        D, tv = C.t_stat(np.bincount(inv, weights=np.asarray(d)), np.bincount(inv).astype(float))
        cell = {**cell, "D": float(D[0]), "t": float(tv[0]), "hi": thr["hi"], "lo": thr["lo"], "blocks": int(len(u)), "fired": fired,
                "pass": bool(D[0] > 0 and tv[0] > thr["hi"]), "contra": bool(D[0] < 0 and tv[0] < thr["lo"])}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="FCROWD later read (fcrowd.later.read_exit)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"exit": read_exit}[part]())
