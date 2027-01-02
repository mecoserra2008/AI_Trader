"""MEC-LZONE-R72-L, the IP-1 later read (frozen at the premise commit; registered before any 2027 state of the window; read once on or
after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chrest.later mec

Stream: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00 UTC,
spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01), the stream of MEC-CHMOM-R72-L, MEC-OIEXH-R72-L, MEC-DRVEXT-R72-L and
MEC-FLOWPTS-R72-F. States: oiexh.common.state_idx (>= 24 h open, before the own exit) at 4h closes t in [2027-01-04, 2027-07-01).
Z = the card's zone point replayed from the lake's Bybit 1h bars (srz.build.lake_1h from 2026-03-01, known by AS_OF) with
common.zone_walk (robust_bc sigma from common.sigma_series; the card's rule: one of the two nearest zones on the favourable side within
2.0 sigma_1h with confluence >= 2). R72 = chmom.common.outcomes (= oiexh.common.r72). D = mean R72(Z on) - mean R72(Z off); t = D / CR1 se
over 30-day state-time blocks from 2027-01-04. supports iff D < 0 and t < the premise's HO lo; contradicts iff D > 0 and t > its HO hi
(premise_a.json null.HO.design_t). DATA-FAILED (inconclusive) with fewer than 300 Z-on or Z-off states with a finite R72 or no BTCUSDT
1h bar opening on or after 2027-09-06. Companion (no weight): the fixed-horizon R72 (stop ignored). Refuses before 2027-09-14 and without
the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.chmom import common as CM

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
BARS_FROM = datetime(2026, 3, 1, tzinfo=UTC)
WIN = (CM.ms(2027, 1, 4), CM.ms(2027, 7, 1))
PINS = ("ai_trader.research.chrest.common", "ai_trader.research.chrest.later", "ai_trader.research.chmom.common", "ai_trader.research.oiexh.common",
        "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.research.srz.zones",
        "ai_trader.research.srz.build", "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def zone_grid(sym: str, close_ms: np.ndarray) -> dict:
    from ai_trader.research.chrest.premise import lake_b1

    b1 = lake_b1(sym, BARS_FROM, AS_OF, AS_OF)
    if b1.height == 0:
        return {"z_up": np.full(len(close_ms), C.NA, np.int8), "z_dn": np.full(len(close_ms), C.NA, np.int8)}
    cm, s, _ = C.sigma_series(b1, AS_OF, sym=sym)
    return C.zone_walk(b1, np.asarray(close_ms, np.int64), cm, s)


def panel(st: dict, trades: list[dict], end_ms: int, win: tuple[int, int]) -> dict:
    from ai_trader.research.oiexh import common as O

    cols = {k: [] for k in ("t", "y", "fh", "Z", "side")}
    grids = {}
    for tr in trades:
        d = st["data"][tr["symbol"]]
        ix = O.state_idx(tr, d, end_ms)
        if len(ix) == 0:
            continue
        t = np.asarray(d["close_ms"], np.int64)[ix]
        m = (t >= win[0]) & (t < win[1])
        if not m.any():
            continue
        ix, t = ix[m], t[m]
        if tr["symbol"] not in grids:
            grids[tr["symbol"]] = zone_grid(tr["symbol"], np.asarray(d["close_ms"], np.int64))
        z = C.state_zone(grids[tr["symbol"]], ix, np.full(len(ix), int(tr["side"])))
        oc = CM.outcomes(tr, d, ix)
        cols["t"].append(t)
        cols["y"].append(oc["R72"])
        cols["fh"].append(oc["R72_fh"])
        cols["Z"].append(np.where(z == 1, CM.ON, np.where(z == 0, CM.OFF, 0)).astype(np.int8))
        cols["side"].append(np.full(len(ix), int(tr["side"])))
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.edge20 import later as EL

    hid = "MEC-LZONE-R72-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null"]["HO"]["design_t"]
    st, closed, opened = EL._stream_trades()
    btc_ok = "BTCUSDT" in st["symbols"] and st["last_1h"].get("BTCUSDT", 0) >= CM.ms(2027, 9, 6)
    cell: dict = {"pass": False, "contra": False, "n_on": 0, "n_off": 0}
    ok = False
    if btc_ok:
        P = panel(st, closed + opened, int(AS_OF.timestamp() * 1000), WIN)
        y, lab = P["y"], P["Z"].astype(np.int8)
        nA, nB = int(((lab == CM.ON) & np.isfinite(y)).sum()), int(((lab == CM.OFF) & np.isfinite(y)).sum())
        cell.update({"n_on": nA, "n_off": nB})
        ok = bool(min(nA, nB) >= 300)
        if ok:
            blk = CM.block_ids(P["t"].astype(np.int64), WIN[0])
            u, inv = np.unique(blk, return_inverse=True)
            D, t = CM.contrast_t(*CM.cb(inv, lab, y, len(u)))
            Df, tf = CM.contrast_t(*CM.cb(inv, lab, P["fh"], len(u)))
            cell = {**cell, "D": float(D[0]), "t": float(t[0]), "lo": thr["lo"], "hi": thr["hi"], "blocks": int(len(u)),
                    "pass": bool(D[0] < 0 and t[0] < thr["lo"]), "contra": bool(D[0] > 0 and t[0] > thr["hi"]),
                    "fixed_horizon_arm": {"D": float(Df[0]), "t": float(tf[0])}}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="CHREST later read (chrest.later.read_mec)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec}[part]())
