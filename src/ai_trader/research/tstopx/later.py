"""TSTOPX IP-1 later reads (frozen at the premise commit; registered before any 2027 data; read once on or after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopx.later mec | cond | slot

All three use EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07
00:00 UTC, 1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01) and entries in
[2027-01-04, 2027-06-28). Each refuses before 2027-09-14 and without this premise's all_pass; data-failed reads are inconclusive.

mec   MEC-TSTOP-R72SIGN-L: closed trades still open at the 72 h mark (edge20.book.time_stop_r fired); u = open net R there < 0;
      l - w; supports iff l - w > max(0.20, the premise's HO hi), contradicts iff l - w < the HO lo (premise_a.json
      mec_null.HO.thresholds). Data-failed with fewer than 40 trades open at the mark or fewer than 10 winners among them, or no
      BTCUSDT 1h bar opening on or after 2027-09-06.
cond  OVL-TSTOPCOND-WS16-L: closed trades; d = R(conditional 72 h stop) - R(signal) (common.cond_r); D = mean d, t over 30-day
      blocks from 2027-01-04; supports iff D > 0 and t > EDGE20's HO hi, contradicts iff D < 0 and t < its lo (premise_a.json
      cond_thresholds.HO). Data-failed with fewer than 60 closed trades or the BTCUSDT bar rule above.
slot  OVL-TSTOPSLOT-WS16-L: candidates (closed and open) entered from 2027-01-04, the 3-slot first-come book with no per-class cap,
      signal exits vs the 72 h time stop with recycled slots; D = S_72 - S_sig (net R per day of admitted trades with a finite R
      entered in the window), t over every 30-day block; supports iff D > 0 and t > the premise's HO hi, contradicts iff D < 0 and
      t < lo (premise_b.json slot_null.HO.design_t). Data-failed with fewer than 40 candidates or the BTCUSDT bar rule above.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.edge20 import book as B

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
PINS = ("ai_trader.research.tstopx.common", "ai_trader.research.tstopx.later", "ai_trader.research.edge20.common", "ai_trader.research.edge20.book",
        "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def _setup(hid: str, now: datetime | None):
    from ai_trader.research.edge20 import later as EL

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    st, closed, opened = EL._stream_trades()
    btc_ok = st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    return pr, st, closed, opened, btc_ok


def _v(cell: dict) -> str:
    return "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")


def _blocks(n_days: float) -> np.ndarray:
    nb = int(np.ceil(n_days / C.BLOCK_D))
    w = np.full(nb, float(C.BLOCK_D))
    w[-1] = n_days - C.BLOCK_D * (nb - 1)
    return w


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    hid = "MEC-TSTOP-R72SIGN-L"
    pr, st, closed, _, btc_ok = _setup(hid, now)
    thr = C.load("premise_a.json")["mec_null"]["HO"]["thresholds"]
    tt = [t for t in closed if WIN[0] <= t["entry_ms"] < WIN[1]]
    mk = [B.time_stop_r(t, st["data"][t["symbol"]]["path"], C.TS_H) for t in tt]
    f = np.asarray([m[1] for m in mk], bool)
    win = np.asarray([float(t["net_r"]) > 0 for t in tt], bool)
    ok = bool(btc_ok and f.sum() >= 40 and (win & f).sum() >= 10)
    cell: dict = {"pass": False, "contra": False, "n_open72": int(f.sum()), "winners": int((win & f).sum())}
    if ok:
        u = np.asarray([m[0] for m in mk], float)[f] < 0
        x = C.lw(u, win[f])
        cell = {**cell, "lw": x, "hi": thr["hi"], "lo": thr["lo"], "pass": bool(x > max(C.LW_MIN, thr["hi"])), "contra": bool(x < thr["lo"])}
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": _v(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="TSTOPX later read (tstopx.later.read_mec)")
    return out


def read_cond(now: datetime | None = None, record: bool = False) -> dict:
    hid = "OVL-TSTOPCOND-WS16-L"
    pr, st, closed, _, btc_ok = _setup(hid, now)
    thr = C.load("premise_a.json")["cond_thresholds"]["HO"]
    tt = [t for t in closed if WIN[0] <= t["entry_ms"] < WIN[1]]
    ok = bool(btc_ok and len(tt) >= 60)
    cell: dict = {"pass": False, "contra": False, "n": len(tt)}
    if ok:
        d = []
        for t in tt:
            r, f = B.time_stop_r(t, st["data"][t["symbol"]]["path"], C.TS_H)
            d.append(C.cond_r(float(t["net_r"]), r, f) - float(t["net_r"]))
        blk = C.block_ids(np.asarray([t["entry_ms"] for t in tt], np.int64), WIN[0])
        _, inv = np.unique(blk, return_inverse=True)
        D, t = C.t_stat(np.bincount(inv, weights=np.asarray(d)), np.bincount(inv).astype(float))
        cell = {**cell, "D": float(D[0]), "t": float(t[0]), "hi": thr["hi"], "lo": thr["lo"],
                "pass": bool(D[0] > 0 and t[0] > thr["hi"]), "contra": bool(D[0] < 0 and t[0] < thr["lo"])}
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": _v(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="TSTOPX later read (tstopx.later.read_cond)")
    return out


def read_slot(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    hid = "OVL-TSTOPSLOT-WS16-L"
    pr, st, closed, opened, btc_ok = _setup(hid, now)
    thr = C.load("premise_b.json")["slot_null"]["HO"]["design_t"]
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L), start_ms=WIN[0])
    ok = bool(btc_ok and len(cd["sym"]) >= 40)
    cell: dict = {"pass": False, "contra": False, "candidates": len(cd["sym"])}
    if ok:
        paths = {s: st["data"][s]["path"] for s in st["symbols"]}
        tab = [{s: frozenset() for s in st["symbols"]}]
        oidx = np.zeros(len(cd["sym"]), np.int64)
        a0 = B.run_book(cd, oidx, tab)["admitted"]
        ex72 = C.exit_times(paths, cd["trades"], C.TS_H)
        a1 = B.run_book({**cd, "exit_ms": ex72}, oidx, tab)["admitted"]
        R0 = cd["R"]
        R1 = R0.copy()
        for i, t in enumerate(cd["trades"]):
            r, f = B.time_stop_r(t, paths[t["symbol"]], C.TS_H)
            if f:
                R1[i] = r
        m = (cd["entry_ms"] >= WIN[0]) & (cd["entry_ms"] < WIN[1])
        w = _blocks((WIN[1] - WIN[0]) / C.DAY)
        b = C.block_ids(cd["entry_ms"], WIN[0])
        d = np.zeros(len(w))
        m1, m0 = m & a1 & np.isfinite(R1), m & a0 & np.isfinite(R0)
        np.add.at(d, b[m1], R1[m1])
        np.add.at(d, b[m0], -R0[m0])
        D, t = C.t_stat(d, w)
        cell = {**cell, "D": float(D[0]), "t": float(t[0]), "hi": thr["hi"], "lo": thr["lo"], "n_sig": int(m0.sum()), "n_72": int(m1.sum()),
                "pass": bool(D[0] > 0 and t[0] > thr["hi"]), "contra": bool(D[0] < 0 and t[0] < thr["lo"])}
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": _v(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="TSTOPX later read (tstopx.later.read_slot)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec, "cond": read_cond, "slot": read_slot}[part]())
