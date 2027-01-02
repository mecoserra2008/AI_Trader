"""OIEXH IP-1 later reads (frozen at the premise commit; registered before any 2027 data of the window; each read once on or after
the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.oiexh.later mec exit

Stream: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00 UTC,
1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01). OI: the card's own venue, the lake's
Bybit open_interest (Lake.read_asof as of 2027-09-07, from 2026-12-01; interval 1h where the symbol has 1h rows, else 4h), a snapshot
known at max(known_ts, event_ts); the card's class by common.card_series / fav_of / klass on the stream's 1h path.
mec  MEC-OIEXH-R72-L: states (common.state_idx, >= 24 h open, before the own exit) at 4h closes t in [2027-01-04, 2027-07-01) of
     every stream trade; R72 = common.r72; D = mean R72(exhausting) - mean R72(fuelled), t over 30-day state-time blocks from
     2027-01-04 (common.contrast_t); supports iff D < 0 and t < the premise's HO lo, contradicts iff D > 0 and t > its HO hi
     (premise_a.json null_mec.HO.design_t). Data-failed (inconclusive) with fewer than 300 'exhausting' or 'fuelled' states with a
     finite R72, or no BTCUSDT 1h bar opening on or after 2027-09-06.
exit OVL-OIEXH-EXIT-WS16-L: closed trades entered in [2027-01-04, 2027-06-28); the card exit at the first 4h close >= 24 h after
     entry and before the own exit whose state is 'exhausting'; funding paid from the lake's Bybit funding (fcrowd.later's reader)
     in both arms; D = mean d, t over 30-day entry blocks; supports iff D > 0 and t > the premise's HO hi, contradicts iff D < 0 and
     t < its lo (premise_a.json null_ovl.HO.design_t). Data-failed with fewer than 60 closed trades or a traded symbol without
     Bybit funding or OI.
Both refuse before 2027-09-14 and without the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN_MEC = (C.ms(2027, 1, 4), C.ms(2027, 7, 1))
WIN_OVL = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
PINS = ("ai_trader.research.oiexh.common", "ai_trader.research.oiexh.later", "ai_trader.research.fcrowd.common", "ai_trader.research.fcrowd.later",
        "ai_trader.research.edge20.common", "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core",
        "ai_trader.agent.trend_sleeves", "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def lake_oi(sym: str) -> dict | None:
    from datetime import datetime as _dt

    from ai_trader.storage.lake import Lake

    lk = Lake()
    for iv in ("1h", "4h"):
        f = lk.read_asof("open_interest", AS_OF, symbols=[sym], start=_dt(2026, 12, 1, tzinfo=UTC), filters={"venue": "bybit", "interval": iv},
                         columns=["event_ts", "open_interest", "known_ts"])
        if f.height >= 5:
            f = f.unique("event_ts").sort("event_ts")
            ts = np.asarray([int(x.timestamp() * 1000) for x in f["event_ts"]], np.int64)
            kn = np.asarray([int(x.timestamp() * 1000) for x in f["known_ts"]], np.int64)
            v = f["open_interest"].to_numpy().astype(float)
            ok = v > 0
            return {"ts": ts[ok], "known": np.maximum.accumulate(np.maximum(kn, ts))[ok], "oi": v[ok], "interval": iv}
    return None


def _setup():
    from ai_trader.research.edge20 import later as EL

    st, closed, opened = EL._stream_trades()
    oi = {s: lake_oi(s) for s in st["symbols"]}
    series = {s: C.card_series(np.asarray(st["data"][s]["close_ms"], np.int64), oi[s], st["data"][s]["path"]) for s in st["symbols"]}
    return st, closed, opened, oi, series


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    hid = "MEC-OIEXH-R72-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null_mec"]["HO"]["design_t"]
    st, closed, opened, _, series = _setup()
    Pn = C.panel(st, closed + opened, series, end_ms=int(AS_OF.timestamp() * 1000))
    m = (Pn["t"] >= WIN_MEC[0]) & (Pn["t"] < WIN_MEC[1])
    y, lab = Pn["R72"][m], Pn["lab"][m]
    nA, nB = int(((lab == C.EXH) & np.isfinite(y)).sum()), int(((lab == C.FUEL) & np.isfinite(y)).sum())
    btc_ok = st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    ok = bool(btc_ok and min(nA, nB) >= 300)
    cell: dict = {"pass": False, "contra": False, "n_exh": nA, "n_fuel": nB}
    if ok:
        blk = C.block_ids(Pn["t"][m], WIN_MEC[0])
        u, inv = np.unique(blk, return_inverse=True)
        D, t = C.contrast_t(*C.contrast_blocks(inv, lab, y, len(u)))
        cell = {**cell, "D": float(D[0]), "t": float(t[0]), "lo": thr["lo"], "hi": thr["hi"], "blocks": int(len(u)),
                "pass": bool(D[0] < 0 and t[0] < thr["lo"]), "contra": bool(D[0] > 0 and t[0] > thr["hi"])}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="OIEXH later read (oiexh.later.read_mec)")
    return out


def read_exit(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.fcrowd.later import bybit_funding_lake

    hid = "OVL-OIEXH-EXIT-WS16-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null_ovl"]["HO"]["design_t"]
    st, closed, _, oi, series = _setup()
    tt = [t for t in closed if WIN_OVL[0] <= t["entry_ms"] < WIN_OVL[1]]
    syms = {t["symbol"] for t in tt}
    fund = {s: bybit_funding_lake(s) for s in syms}
    btc_ok = st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    ok = bool(btc_ok and len(tt) >= 60 and all(fund[s] is not None and oi[s] is not None for s in syms))
    cell: dict = {"pass": False, "contra": False, "n": len(tt)}
    if ok:
        costs = TS._costs()
        d, fired = [], 0
        for t in tt:
            s = t["symbol"]
            mk = C.trade_marks(t, st["data"][s], fund[s], costs)
            se, ix = series[s], mk["idx"]
            lab = C.klass(C.fav_of(se["dpx24"][ix], se["s24"][ix], int(t["side"])), se["dln24"][ix])
            k = C.first_fire((lab == C.EXH) & (mk["t"] - int(t["entry_ms"]) >= C.MIN_AGE_H * C.H1))
            fired += int(k is not None)
            d.append(C.exit_r(mk, k) - C.exit_r(mk, None))
        blk = C.block_ids(np.asarray([t["entry_ms"] for t in tt], np.int64), WIN_OVL[0])
        u, inv = np.unique(blk, return_inverse=True)
        D, tv = C.t_stat(np.bincount(inv, weights=np.asarray(d)), np.bincount(inv).astype(float))
        cell = {**cell, "D": float(D[0]), "t": float(tv[0]), "hi": thr["hi"], "lo": thr["lo"], "blocks": int(len(u)), "fired": fired,
                "pass": bool(D[0] > 0 and tv[0] > thr["hi"]), "contra": bool(D[0] < 0 and tv[0] < thr["lo"])}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="OIEXH later read (oiexh.later.read_exit)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec, "exit": read_exit}[part]())
