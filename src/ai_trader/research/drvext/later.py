"""DRVEXT IP-1 later read (frozen at the premise commit; registered before any 2027 data of the window; read once on or after the
stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.drvext.later mec

Stream: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00 UTC,
1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01). The card's driver point from the
stream's own Bybit 1h bars (BTCUSDT's and the coin's; the card's own venue) by common.btc_series / beta_at / fav_dir / point on BTC's
4h close grid.
mec  MEC-DRVEXT-R72-L: states (oiexh.common.state_idx, >= 24 h open, before the own exit) of every non-BTC stream trade at 4h closes t
     in [2027-01-04, 2027-07-01); R72 = common.r72x; D = mean R72(on) - mean R72(off), t over 30-day state-time blocks from 2027-01-04
     (oiexh.common.contrast_t); supports iff D < 0 and t < the premise's HO lo, contradicts iff D > 0 and t > its HO hi
     (premise_a.json null_mec.HO.design_t). Data-failed (inconclusive) with fewer than 300 'on' or 'off' states with a finite R72, or
     no BTCUSDT 1h bar opening on or after 2027-09-06.
Refuses before 2027-09-14 and without the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN_MEC = (C.ms(2027, 1, 4), C.ms(2027, 7, 1))
PINS = ("ai_trader.research.drvext.common", "ai_trader.research.drvext.later", "ai_trader.research.oiexh.common", "ai_trader.research.edge20.common",
        "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves",
        "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.edge20 import later as EL

    hid = "MEC-DRVEXT-R72-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null_mec"]["HO"]["design_t"]
    st, closed, opened = EL._stream_trades()
    btc_ok = C.DRIVER in st["symbols"] and st["last_1h"].get(C.DRIVER, 0) >= C.ms(2027, 9, 6)
    cell: dict = {"pass": False, "contra": False, "n_on": 0, "n_off": 0}
    ok = False
    if btc_ok:
        bs = C.btc_grid(st)
        Pn = C.panel(st, closed + opened, bs, end_ms=int(AS_OF.timestamp() * 1000))
        m = (Pn["t"] >= WIN_MEC[0]) & (Pn["t"] < WIN_MEC[1])
        y, lab = Pn["R72"][m], Pn["lab"][m]
        nA, nB = int(((lab == C.ON) & np.isfinite(y)).sum()), int(((lab == C.OFF) & np.isfinite(y)).sum())
        cell.update({"n_on": nA, "n_off": nB})
        ok = bool(min(nA, nB) >= 300)
        if ok:
            blk = C.block_ids(Pn["t"][m], WIN_MEC[0])
            u, inv = np.unique(blk, return_inverse=True)
            D, t = C.contrast_t(*C.contrast_blocks(inv, lab, y, len(u), C.ON, C.OFF))
            cell = {**cell, "D": float(D[0]), "t": float(t[0]), "lo": thr["lo"], "hi": thr["hi"], "blocks": int(len(u)),
                    "pass": bool(D[0] < 0 and t[0] < thr["lo"]), "contra": bool(D[0] > 0 and t[0] > thr["hi"])}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="DRVEXT later read (drvext.later.read_mec)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec}[part]())
