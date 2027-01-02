"""MEC-CHMOM-R72-L, the IP-1 later read (frozen at the premise commit; registered before any 2027 state of the window; read once on or
after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chmom.later mec

Stream: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00 UTC,
the 4h stop sigma robust_bc, 1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01), the same stream
as MEC-OIEXH-R72-L, MEC-DRVEXT-R72-L and MEC-FLOWPTS-R72-F. States: oiexh.common.state_idx (>= 24 h open, before the own exit) at 4h
closes t in [2027-01-04, 2027-07-01). F_M = challenge3d.v1's verdict over M_level / M_slope / M_stop != 'continuation intact'
(common.m_points / verdict_codes: a = round(side x s_t, 3) with s the stream's zoo_ew, slope = round(a_t - a_{t-6}, 3), stop_sig =
|ln(stop / close_t)| / the stream's sigma_4h at t). R72 = oiexh.common.r72. D = mean R72(F_M on) - mean R72(F_M off); t = D / CR1 se
over 30-day state-time blocks from 2027-01-04. supports iff D < 0 and t < the premise's HO lo; contradicts iff D > 0 and t > its HO hi
(premise_a.json null_mec.HO.design_t). DATA-FAILED (inconclusive) with fewer than 300 F_M-on or F_M-off states with a finite R72 or no
BTCUSDT 1h bar opening on or after 2027-09-06. Companion (no weight): the fixed-horizon R72 (stop ignored). Refuses before 2027-09-14
and without the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 7, 1))
PINS = ("ai_trader.research.chmom.common", "ai_trader.research.chmom.later", "ai_trader.research.oiexh.common", "ai_trader.research.edge20.common",
        "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves",
        "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def panel(st: dict, trades: list[dict], end_ms: int, win: tuple[int, int]) -> dict:
    from ai_trader.research.oiexh import common as O

    cols = {k: [] for k in ("t", "y", "fh", "F_M", "side")}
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
        s = np.asarray(d["s"], float)
        sd = float(tr["side"])
        a = C.r3(sd * s[ix])
        sl = C.r3(sd * s[ix] - sd * np.where(ix >= 6, s[np.maximum(ix - 6, 0)], np.nan))
        sig = np.asarray(d["sigma"], float)[ix]
        with np.errstate(invalid="ignore", divide="ignore"):
            ss = np.where(sig > 0, np.abs(np.log(float(tr["stop"]) / np.asarray(d["close"], float)[ix])) / sig, np.nan)
        oc = C.outcomes(tr, d, ix)
        cols["t"].append(t)
        cols["y"].append(oc["R72"])
        cols["fh"].append(oc["R72_fh"])
        cols["F_M"].append(C.flag(C.verdict_codes(C.m_points(a, sl, ss), C.M_KEYS)))
        cols["side"].append(np.full(len(ix), int(tr["side"])))
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.edge20 import later as EL

    hid = "MEC-CHMOM-R72-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null_mec"]["HO"]["design_t"]
    st, closed, opened = EL._stream_trades()
    btc_ok = "BTCUSDT" in st["symbols"] and st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    cell: dict = {"pass": False, "contra": False, "n_on": 0, "n_off": 0}
    ok = False
    if btc_ok:
        P = panel(st, closed + opened, int(AS_OF.timestamp() * 1000), WIN)
        y, lab = P["y"], P["F_M"].astype(np.int8)
        nA, nB = int(((lab == C.ON) & np.isfinite(y)).sum()), int(((lab == C.OFF) & np.isfinite(y)).sum())
        cell.update({"n_on": nA, "n_off": nB})
        ok = bool(min(nA, nB) >= 300)
        if ok:
            blk = C.block_ids(P["t"].astype(np.int64), WIN[0])
            u, inv = np.unique(blk, return_inverse=True)
            D, t = C.contrast_t(*C.cb(inv, lab, y, len(u)))
            Df, tf = C.contrast_t(*C.cb(inv, lab, P["fh"], len(u)))
            cell = {**cell, "D": float(D[0]), "t": float(t[0]), "lo": thr["lo"], "hi": thr["hi"], "blocks": int(len(u)),
                    "pass": bool(D[0] < 0 and t[0] < thr["lo"]), "contra": bool(D[0] > 0 and t[0] > thr["hi"]),
                    "fixed_horizon_arm": {"D": float(Df[0]), "t": float(tf[0])}}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="CHMOM later read (chmom.later.read_mec)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec}[part]())
