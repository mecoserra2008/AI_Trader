"""CHMOM's open-state panel on EDGE20's frozen Binance stream: OIEXH's states (>= 24 h open, before the own exit) with every
bar-replayable card point rebuilt point in time by the frozen replicas (spec A's a / slope / stop distance from the stream; FCROWD's
funding percentile; OIEXH's OI class; DRVEXT's driver level test and BTC fading), the two verdicts, R72 and its companions.

flags(P, G, k) rebuilds the points and verdicts with every side-free feature series shifted by k whole days (k = 0: the real
series): a symbol's spec A signal, funding percentile and 24 h OI change (OIEXH's construction, the price side real), BTC's two gap
series and BTC's signal (DRVEXT's construction); each state's side, beta sign, stop distance (M_stop) and R72 stay real.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.drvext import common as D
from ai_trader.research.fcrowd import common as FC
from ai_trader.research.oiexh import common as O

from . import common as C


def grids(st: dict) -> dict:
    """Side-free feature series per symbol on its own 4h close grid, and BTC's driver series."""
    out = {"sym": {}}
    for s in st["symbols"]:
        d = st["data"][s]
        cm = np.asarray(d["close_ms"], np.int64)
        se = O.card_series(cm, O.load_oi(s), d["path"])
        fu = FC.load_funding(s)
        out["sym"][s] = {"s": np.asarray(d["s"], float), "pct": FC.pct_at(fu, cm), "dln24": se["dln24"], "dpx24": se["dpx24"], "s24": se["s24"],
                         "oi_ok": se["oi_ok"], "sigma": np.asarray(d["sigma"], float), "close": np.asarray(d["close"], float)}
        C.log(f"[grids] {s}: {len(cm)} closes; funding {'yes' if fu is not None else 'no'}; oi_ok {float(np.mean(se['oi_ok'])):.3f}")
    out["btc"] = D.btc_grid(st)
    return out


def build(st: dict, trades: list[dict], G: dict) -> dict:
    """The panel (one row per state) with real features, R72, the stop indicator, the fixed-horizon R72, the own-exit arm, the
    BTC-hedged R72 (non-BTC states), the real points and both verdicts."""
    from ai_trader.research.oiexh import run as ORUN

    syms = st["symbols"]
    series = {s: {"dln24": G["sym"][s]["dln24"], "dpx24": G["sym"][s]["dpx24"], "s24": G["sym"][s]["s24"]} for s in syms}
    Po = O.panel(st, trades, series, with_r72=True)
    n = len(Po["t"])
    P = {k: Po[k] for k in ("trade", "sym", "t", "side", "idx", "fav", "dln")}
    P["R72_oiexh"] = Po["R72"]
    for k in ("R72", "R72_fh", "ds", "den", "own"):
        P[k] = np.full(n, np.nan)
    P["stop72"] = np.zeros(n, bool)
    rows = {}
    for tn in np.unique(P["trade"]):
        m = np.flatnonzero(P["trade"] == tn)
        rows[int(tn)] = m
        tr = trades[int(tn)]
        d = st["data"][tr["symbol"]]
        oc = C.outcomes(tr, d, P["idx"][m])
        P["R72"][m], P["stop72"][m], P["R72_fh"][m], P["ds"][m] = oc["R72"], oc["stop72"], oc["R72_fh"], oc["ds"]
        P["den"][m] = oc["den"]
        P["own"][m] = ORUN._own_exit_r72(tr, d, P["idx"][m], oc["R72"])
    P["_trade_rows"] = rows
    # driver (DRVEXT's panel on the same trades: non-BTC states in the same order)
    bs = G["btc"]
    Pd = D.panel(st, trades, bs)
    btc_i = syms.index(C.BTC)
    nb = P["sym"] != btc_i
    P["drv_order_equal"] = bool(np.array_equal(Pd["t"], P["t"][nb]) and np.array_equal(Pd["trade"], P["trade"][nb]))
    P["gi"] = np.full(n, -1, np.int64)
    P["fav_drv"] = np.zeros(n, np.int64)
    P["beta"] = np.full(n, np.nan)
    P["hedged"] = np.full(n, np.nan)
    P["gi"][nb], P["fav_drv"][nb], P["beta"][nb] = Pd["gi"], Pd["fav"], Pd["beta"]
    P["hedged"][nb] = D.hedged(Pd)
    P["stop_sig"] = np.full(n, np.nan)
    for n_s, s in enumerate(syms):
        m = P["sym"] == n_s
        g = G["sym"][s]
        ix = P["idx"][m]
        sig = g["sigma"][ix]
        px = g["close"][ix]
        stop = np.asarray([float(trades[int(k)]["stop"]) for k in P["trade"][m]])
        with np.errstate(invalid="ignore", divide="ignore"):
            P["stop_sig"][m] = np.where((sig > 0) & np.isfinite(sig), np.abs(np.log(stop / px)) / sig, np.nan)
    P["era"] = C.era_of(P["t"])
    P.update(flags(P, G, 0, syms))
    return P


def flags(P: dict, G: dict, k: int, syms: list[str]) -> dict:
    """Points and verdicts with every side-free series shifted by k whole days (k = 0: real)."""
    n = len(P["t"])
    a, slope, pct = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    dln = np.full(n, np.nan)
    for n_s, s in enumerate(syms):
        m = P["sym"] == n_s
        if not m.any():
            continue
        g = G["sym"][s]
        sv = g["s"] if k == 0 else C.shift_series(g["s"], np.isfinite(g["s"]), k)
        pv = g["pct"] if k == 0 else C.shift_series(g["pct"], np.isfinite(g["pct"]), k)
        dv = g["dln24"] if k == 0 else C.shift_series(g["dln24"], g["oi_ok"], k)
        ix = P["idx"][m]
        sd = P["side"][m].astype(float)
        a[m] = sd * sv[ix]
        prev = np.where(ix >= 6, sv[np.maximum(ix - 6, 0)], np.nan)
        slope[m] = sd * sv[ix] - sd * prev
        pct[m] = pv[ix]
        dln[m] = dv[ix]
    a3 = C.r3(a)
    sl3 = C.r3(slope)
    pts = C.m_points(a3, sl3, P["stop_sig"])
    fund = np.full(n, -1, np.int8)
    for sd in (1, -1):
        m = (P["side"] == sd) & np.isfinite(pct)
        fund[m] = FC.crowded(pct[m], sd).astype(np.int8)
    pts["P_funding"] = fund
    lab_oi = O.klass(P["fav"], dln)
    pts["P_oi"] = np.where(lab_oi == O.NA, -1, np.where(np.isin(lab_oi, (O.EXH, O.COV, O.BLD)), 1, 0)).astype(np.int8)
    bs = G["btc"]
    if k == 0:
        gu, gd, sb = bs["gap_up"], bs["gap_dn"], bs["s"]
    else:
        gu, gd = D.placebo_gaps(bs, k)
        sb = C.shift_series(bs["s"], np.isfinite(bs["s"]), k)
    lab_d = D.labels(gu, gd, P["gi"], P["fav_drv"])
    fad = D.fading(sb, P["gi"], P["fav_drv"])
    pts["L_driver"] = np.where((P["gi"] < 0) | (lab_d == D.NA), -1, np.where((lab_d == D.ON) | fad, 1, 0)).astype(np.int8)
    v_M = C.verdict_codes(pts, C.M_KEYS)
    v_v1 = C.verdict_codes(pts, C.V1_KEYS)
    v_core = C.verdict_codes(pts, ("M_level", "M_slope", "M_stop", "P_funding", "P_oi"))
    return {**pts, "a": a3, "slope": sl3, "pct": pct, "v_M": v_M, "v_v1": v_v1, "v_core": v_core, "F_M": C.flag(v_M), "F_v1": C.flag(v_v1),
            "F_core": C.flag(v_core)}


_ = math  # noqa: F841
