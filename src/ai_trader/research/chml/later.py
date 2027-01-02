"""OSA-CHML-R72-L, the IP-1 later read (frozen at the premise commit; registered before any 2027 state of the window; read once on or
after the stated date).

    CHML_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chml.later read

Models: common.pipeline refitted deterministically (same code, seeds and family choice inside the training fold) on the historical
panel (common.build_panel on EDGE20's frozen Binance stream) with one origin, 2027-01-04: training rows = historical states with
t + 72 h <= 2026-12-05, thinned to 00:00 UTC; the family chosen on the training set's last 180 days; the baseline logistic on S_M.
Test states: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L 1h bars, frames as of 2027-09-07
00:00 UTC, spec A walked at k 4.0 from 2026-09-01), OIEXH's states (>= 24 h open, before the own exit) at 4h closes in
[2027-01-04, 2027-07-01), the same stream, window and read date as MEC-CHMOM-R72-L. Features on the card's own venue: a / slope /
stop_sig from the stream; fund_side from the lake's Bybit funding (fcrowd.later.bybit_funding_lake, fcrowd.common.pct_at); dln_oi and
fav24 from the lake's Bybit OI (oiexh.later.lake_oi, oiexh.common.card_series / panel); drv_gap from the stream's BTCUSDT
(drvext.common.btc_grid / panel); zone_d from chrest.later.zone_grid (the lake's Bybit 1h bars). Target 1[R72 < 0] (oiexh.common.r72).
d_i = LL_i(baseline) - LL_i(model); t = mean d / CR1 se over 30-day state-time blocks from 2027-01-04. supports iff mean d > 0 and
t > the premise's HO hi; contradicts iff t < its HO lo (premise.json nulls.HO.lines). DATA-FAILED (inconclusive) with fewer than
2,000 window states with a finite R72, or no BTCUSDT 1h bar opening on or after 2027-09-06. Companions (no weight): by side, the
fixed-horizon target. Refuses before 2027-09-14 and without the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
ORIGIN = C.ms(2027, 1, 4)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 7, 1))
MIN_STATES = 2000
PINS = ("ai_trader.research.chml.common", "ai_trader.research.chml.later", "ai_trader.research.chmom.common", "ai_trader.research.chmom.panel",
        "ai_trader.research.oiexh.common", "ai_trader.research.oiexh.later", "ai_trader.research.drvext.common", "ai_trader.research.fcrowd.common",
        "ai_trader.research.fcrowd.later", "ai_trader.research.chrest.common", "ai_trader.research.chrest.later", "ai_trader.research.edge20.later",
        "ai_trader.research.tstop.core", "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def panel(st: dict, trades: list[dict], end_ms: int, win: tuple[int, int]) -> dict:
    """The window's states with the nine features, S_M and targets, built from the later stream's own sources."""
    from ai_trader.research.chmom import common as CM
    from ai_trader.research.chrest import later as ZL
    from ai_trader.research.drvext import common as D
    from ai_trader.research.fcrowd import common as FC
    from ai_trader.research.fcrowd import later as FL
    from ai_trader.research.oiexh import common as O
    from ai_trader.research.oiexh import later as OL

    syms = st["symbols"]
    series, pct, zg = {}, {}, {}
    for s in syms:
        d = st["data"][s]
        cm = np.asarray(d["close_ms"], np.int64)
        se = O.card_series(cm, OL.lake_oi(s), d["path"])
        series[s] = {"dln24": se["dln24"], "dpx24": se["dpx24"], "s24": se["s24"]}
        pct[s] = FC.pct_at(FL.bybit_funding_lake(s), cm)
    Po = O.panel(st, trades, series, with_r72=True, end_ms=end_ms)
    keep = (Po["t"] >= win[0]) & (Po["t"] < win[1])
    n = int(keep.sum())
    cols = {k: np.full(n, np.nan) for k in ("a", "slope", "stop_sig", "fund_side", "dln_oi", "fav24", "drv_gap", "zone_d", "R72", "R72_fh", "S_M")}
    tt, sd_, tr_ = Po["t"][keep], Po["side"][keep], Po["trade"][keep]
    cols["dln_oi"], cols["fav24"], cols["R72"] = np.asarray(Po["dln"][keep], float), np.asarray(Po["fav"][keep], float), Po["R72"][keep]
    idx = Po["idx"][keep]
    symi = Po["sym"][keep]
    bs = D.btc_grid(st) if D.DRIVER in syms else None
    dmap = {}
    if bs is not None:
        Pd = D.panel(st, trades, bs, end_ms=end_ms, with_r72=False)
        for k in range(len(Pd["t"])):
            dmap[(int(Pd["trade"][k]), int(Pd["t"][k]))] = (int(Pd["gi"][k]), int(Pd["fav"][k]))
    for k in range(n):
        tr = trades[int(tr_[k])]
        s = tr["symbol"]
        d = st["data"][s]
        i = int(idx[k])
        side = int(sd_[k])
        sv = np.asarray(d["s"], float)
        a = CM.r3(np.array([side * sv[i]]))[0]
        sl = CM.r3(np.array([side * sv[i] - side * sv[i - 6]]))[0] if i >= 6 else np.nan
        sig = float(np.asarray(d["sigma"], float)[i])
        px = float(np.asarray(d["close"], float)[i])
        ss = abs(np.log(float(tr["stop"]) / px)) / sig if sig > 0 else np.nan
        cols["a"][k], cols["slope"][k], cols["stop_sig"][k] = a, sl, ss
        pts = CM.m_points(np.array([a]), np.array([sl]), np.array([ss]))
        cols["S_M"][k] = C.s_m(pts["M_level"], pts["M_slope"], pts["M_stop"])[0]
        p = pct[s][i]
        cols["fund_side"][k] = p if side > 0 else 1.0 - p
        key = (int(tr_[k]), int(tt[k]))
        if bs is not None and key in dmap:
            gi, fv = dmap[key]
            cols["drv_gap"][k] = C.drv_gap(bs["gap_up"], bs["gap_dn"], np.array([gi]), np.array([fv]))[0]
        if s not in zg:
            zg[s] = ZL.zone_grid(s, np.asarray(d["close_ms"], np.int64))
        z = zg[s]
        if "d_near1_up" in z:
            cols["zone_d"][k] = C.zone_d(np.array([z["d_near1_up"][i]]), np.array([z["d_near1_dn"][i]]), np.array([side]))[0]
        cols["R72_fh"][k] = CM.outcomes(tr, d, np.array([i]))["R72_fh"][0]
    X = np.column_stack([cols[f] if f != "side" else sd_.astype(float) for f in C.FEATS])
    y = np.where(np.isfinite(cols["R72"]), (cols["R72"] < 0).astype(float), np.nan)
    yf = np.where(np.isfinite(cols["R72_fh"]), (cols["R72_fh"] < 0).astype(float), np.nan)
    return {"X": X, "y": y, "y_fh": yf, "S_M": cols["S_M"], "t": tt, "side": sd_, "symi": symi}


def read(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.edge20 import later as EL

    hid = "OSA-CHML-R72-L"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    ln = pr["nulls"]["HO"]["lines"]
    st, closed, opened = EL._stream_trades()
    btc_ok = "BTCUSDT" in st["symbols"] and st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    cell: dict = {"pass": False, "contra": False, "n": 0}
    ok = False
    if btc_ok:
        Q = panel(st, closed + opened, int(AS_OF.timestamp() * 1000), WIN)
        fin = np.isfinite(Q["y"])
        cell["n"] = int(fin.sum())
        ok = cell["n"] >= MIN_STATES
        if ok:
            sh, c_h, o_h = C.load_stream()
            P, F = C.build_panel(sh, c_h + o_h)
            Xa = np.vstack([F["X"], Q["X"]])
            ya = np.r_[F["y"], Q["y"]]
            Sa = np.r_[F["S_M"], Q["S_M"]]
            ta = np.r_[P["t"], Q["t"]]
            r = C.pipeline(Xa, ya, Sa, ta, [(ORIGIN, WIN[1])])
            nh = len(F["y"])
            pb, pm = r["p_base"][nh:], r["p_model"][nh:]
            d = C.logloss_i(Q["y"], pb) - C.logloss_i(Q["y"], pm)
            blk = C.seg_blocks(Q["t"], WIN[0])
            m, se, t = C.cr1_t(d, blk)
            side = {nm: C.cr1_t(d[Q["side"] == v], blk[Q["side"] == v])[:3] for nm, v in (("long", 1), ("short", -1))}
            cell = {**cell, "d": m, "se": se, "t": t, "lo": ln["lo"], "hi": ln["hi"], "chosen": r["chosen"], "by_side": side,
                    "pass": bool(m > 0 and t > ln["hi"]), "contra": bool(t < ln["lo"])}
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": ok}, note="CHML later read (chml.later.read)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"read": read}[part]())
